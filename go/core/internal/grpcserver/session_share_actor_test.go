package grpcserver

import (
	"context"
	"net"
	"testing"

	"github.com/stretchr/testify/require"
	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/grpc/metadata"
	"google.golang.org/grpc/status"
	"google.golang.org/grpc/test/bufconn"

	apiv1 "github.com/kagent-dev/kagent/go/api/gen/kagent/api/v1"
	"github.com/kagent-dev/kagent/go/core/internal/database"
	"github.com/kagent-dev/kagent/go/core/internal/dbtest"
	authimpl "github.com/kagent-dev/kagent/go/core/internal/httpserver/auth"
	"github.com/kagent-dev/kagent/go/core/internal/jwttest"
	"github.com/kagent-dev/kagent/go/core/internal/runtimeauth"
	sessionsvc "github.com/kagent-dev/kagent/go/core/internal/service/session"
	"github.com/kagent-dev/kagent/go/core/internal/substrate"
	"github.com/kagent-dev/kagent/go/core/pkg/auth"
)

func TestActorSessionShareThroughGRPC(t *testing.T) {
	dsn := dbtest.StartT(context.WithoutCancel(t.Context()), t)
	dbtest.MigrateT(t, dsn, false)
	db, err := database.Connect(t.Context(), &database.PostgresConfig{Pool: dbtest.PoolConfig(dsn)})
	require.NoError(t, err)
	t.Cleanup(db.Close)
	store := database.NewClient(db, "public")
	issuer := jwttest.New(t)
	verifier, err := substrate.NewActorJWTVerifier(t.Context(), issuer.URL, issuer.CAFile, substrate.RuntimeJWTAudience)
	require.NoError(t, err)

	t.Run("Given actor shares are off, when an Actor shares its own Session, assert that it is denied", func(t *testing.T) {
		session := createTaskStoreSession(t, store)
		sessions := startActorShareServer(t, store, verifier, issuer.URL, runtimeauth.ActorPolicy{})

		_, err := sessions.CreateSessionShare(actorContext(t, issuer, session), &apiv1.CreateSessionShareRequest{SessionId: session.Id})

		require.Equal(t, codes.PermissionDenied, status.Code(err))
	})

	t.Run("Given actor shares are on, when an Actor shares its own Session, assert that the creator owns a share another user can read through", func(t *testing.T) {
		session := createTaskStoreSession(t, store)
		sessions := startActorShareServer(t, store, verifier, issuer.URL, runtimeauth.ActorPolicy{ShareOwnSession: true})

		created, err := sessions.CreateSessionShare(actorContext(t, issuer, session), &apiv1.CreateSessionShareRequest{SessionId: session.Id})

		require.NoError(t, err)
		require.Nil(t, created.GetShare().GetExpiresAt())
		listed, err := sessions.ListSessionShares(userContext(t, session.Creator), &apiv1.ListSessionSharesRequest{SessionId: session.Id})
		require.NoError(t, err)
		require.Len(t, listed.GetShares(), 1)
		require.Equal(t, created.GetShare().GetId(), listed.GetShares()[0].GetId())
		visitor := userContext(t, "bob")
		_, err = sessions.GetSession(visitor, &apiv1.GetSessionRequest{SessionId: session.Id})
		require.Error(t, err)
		_, err = sessions.GetSession(metadata.AppendToOutgoingContext(visitor, "x-share-token", created.GetToken()), &apiv1.GetSessionRequest{SessionId: session.Id})
		require.NoError(t, err)
	})

	t.Run("Given actor shares are on, when an Actor shares another Session, assert that it is denied", func(t *testing.T) {
		session := createTaskStoreSession(t, store)
		other := createTaskStoreSession(t, store)
		sessions := startActorShareServer(t, store, verifier, issuer.URL, runtimeauth.ActorPolicy{ShareOwnSession: true})

		_, err := sessions.CreateSessionShare(actorContext(t, issuer, session), &apiv1.CreateSessionShareRequest{SessionId: other.Id})

		require.Equal(t, codes.PermissionDenied, status.Code(err))
		listed, err := sessions.ListSessionShares(userContext(t, other.Creator), &apiv1.ListSessionSharesRequest{SessionId: other.Id})
		require.NoError(t, err)
		require.Empty(t, listed.GetShares())
	})
}

func startActorShareServer(t *testing.T, store *database.Client, verifier *substrate.ActorJWTVerifier, issuerURL string, policy runtimeauth.ActorPolicy) apiv1.SessionServiceClient {
	t.Helper()
	listener := bufconn.Listen(DefaultMaxMessageSize)
	authorizer := runtimeauth.NewAuthorizer(auth.NoopAuthorizer{}, store, policy)
	server, err := New(Config{
		Listener: listener, SystemService: testSystemService(), ShareStore: store,
		Authenticator:  runtimeauth.NewProvider(&authimpl.InsecureAuthenticator{}, verifier, store, issuerURL),
		SessionService: sessionsvc.NewService(store, authorizer, nil),
	})
	require.NoError(t, err)
	serverCtx, stopServer := context.WithCancel(t.Context())
	done := make(chan error, 1)
	go func() { done <- server.Start(serverCtx) }()
	t.Cleanup(func() {
		stopServer()
		require.NoError(t, <-done)
	})
	conn, err := grpc.NewClient("passthrough:///sessions", grpc.WithTransportCredentials(insecure.NewCredentials()),
		grpc.WithContextDialer(func(context.Context, string) (net.Conn, error) { return listener.Dial() }))
	require.NoError(t, err)
	t.Cleanup(func() { require.NoError(t, conn.Close()) })
	return apiv1.NewSessionServiceClient(conn)
}

func actorContext(t *testing.T, issuer *jwttest.Issuer, session *apiv1.Session) context.Context {
	t.Helper()
	token := issuer.Token(t, issuer.Claims("team-a", substrate.ActorName(session.Id), "actor-uid"))
	return metadata.NewOutgoingContext(t.Context(), metadata.Pairs("authorization", "Bearer "+token))
}

func userContext(t *testing.T, user string) context.Context {
	t.Helper()
	return metadata.NewOutgoingContext(t.Context(), metadata.Pairs("x-user-id", user))
}
