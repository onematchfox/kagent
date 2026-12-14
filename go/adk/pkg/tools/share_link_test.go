package tools

import (
	"context"
	"net"
	"os"
	"path/filepath"
	"testing"

	"github.com/google/uuid"
	"github.com/stretchr/testify/require"
	adkagent "google.golang.org/adk/v2/agent"
	"google.golang.org/grpc"
	"google.golang.org/grpc/metadata"

	"github.com/kagent-dev/kagent/go/adk/pkg/controllerclient"
	apiv1 "github.com/kagent-dev/kagent/go/api/gen/kagent/api/v1"
)

func TestCreateShareLink(t *testing.T) {
	t.Run("Given a runtime serving a Session, when the agent creates a share link, assert that the Actor shares that Session and gets the UI link", func(t *testing.T) {
		sessionID := uuid.NewString()
		sessions := &recordingSessions{token: "share-token"}
		tl := newShareLinkFixture(t, sessions, "session-"+sessionID+"\n", "https://kagent.example.com/")

		result, err := runShareLink(t, tl)

		require.NoError(t, err)
		require.Equal(t, "https://kagent.example.com/shared/agent/"+sessionID+"/share-token", result["url"])
		require.Equal(t, sessionID, sessions.request.GetSessionId())
		require.Equal(t, []string{"Bearer placeholder"}, sessions.metadata.Get("authorization"))
		require.Empty(t, sessions.metadata.Get("x-user-id"))
	})

	t.Run("Given no UI base URL, when the agent creates a share link, assert that it gets the link's path", func(t *testing.T) {
		sessionID := uuid.NewString()
		tl := newShareLinkFixture(t, &recordingSessions{token: "share-token"}, "session-"+sessionID, "")

		result, err := runShareLink(t, tl)

		require.NoError(t, err)
		require.Equal(t, "/shared/agent/"+sessionID+"/share-token", result["url"])
	})

	t.Run("Given a runtime without a Session identity, when the agent creates a share link, assert that it fails without calling the controller", func(t *testing.T) {
		sessions := &recordingSessions{token: "share-token"}
		tl := newShareLinkFixture(t, sessions, "sandbox-"+uuid.NewString(), "")

		_, err := runShareLink(t, tl)

		require.ErrorContains(t, err, "unexpected runtime actor name")
		require.Nil(t, sessions.request)
	})
}

type recordingSessions struct {
	apiv1.UnimplementedSessionServiceServer
	token    string
	request  *apiv1.CreateSessionShareRequest
	metadata metadata.MD
}

func (s *recordingSessions) CreateSessionShare(ctx context.Context, request *apiv1.CreateSessionShareRequest) (*apiv1.CreateSessionShareResponse, error) {
	s.request = request
	s.metadata, _ = metadata.FromIncomingContext(ctx)
	return &apiv1.CreateSessionShareResponse{Share: &apiv1.SessionShare{SessionId: request.GetSessionId()}, Token: s.token}, nil
}

func newShareLinkFixture(t *testing.T, sessions apiv1.SessionServiceServer, identity, baseURL string) runnableTool {
	t.Helper()
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	require.NoError(t, err)
	server := grpc.NewServer()
	apiv1.RegisterSessionServiceServer(server, sessions)
	go func() { _ = server.Serve(listener) }()
	t.Cleanup(server.Stop)

	controller, err := controllerclient.New(controllerclient.Config{APIURL: "http://" + listener.Addr().String()})
	require.NoError(t, err)
	t.Cleanup(func() { _ = controller.Close() })

	identityPath := filepath.Join(t.TempDir(), "name")
	require.NoError(t, os.WriteFile(identityPath, []byte(identity), 0o600))
	tl, err := NewCreateShareLinkTool(controller, identityPath, baseURL)
	require.NoError(t, err)
	runner, ok := tl.(runnableTool)
	require.True(t, ok)
	return runner
}

func runShareLink(t *testing.T, tl runnableTool) (map[string]any, error) {
	t.Helper()
	return tl.Run(&fakeToolContext{StrictContextMock: adkagent.NewStrictContextMock(t.Context())}, map[string]any{})
}
