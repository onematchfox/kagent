package tool

import (
	"context"
	"net/http"
	"net/http/httptest"
	"sync"
	"testing"

	"github.com/modelcontextprotocol/go-sdk/mcp"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"sigs.k8s.io/controller-runtime/pkg/client"

	"github.com/kagent-dev/kagent/go/api/v1alpha3"
)

func TestDiscoveryCredential(t *testing.T) {
	t.Run("Given a tokenPassthrough server with a discovery credential, when the controller discovers tools, assert that the server receives the credential and other headers", func(t *testing.T) {
		fixture := newDiscoveryFixture(t)
		fixture.GivenServer(func(spec *v1alpha3.RemoteMCPServerSpec) {
			spec.TokenPassthrough = new(true)
			spec.HeadersFrom = []v1alpha3.ValueRef{{Name: "X-Tenant", Value: "acme"}}
			spec.Discovery = discoveryAuth("Authorization", new("Bearer "))
		})

		tools, err := fixture.WhenDiscoverTools()

		require.NoError(t, err)
		assert.Equal(t, []string{"echo"}, toolNames(tools))
		fixture.AssertThatEveryRequestCarried("Authorization", "Bearer discovery-token")
		fixture.AssertThatEveryRequestCarried("X-Tenant", "acme")
	})

	t.Run("Given a tokenPassthrough server with a discovery credential, when an MCP Apps client lists tools, assert that the credential is not sent", func(t *testing.T) {
		fixture := newDiscoveryFixture(t)
		fixture.GivenServer(func(spec *v1alpha3.RemoteMCPServerSpec) {
			spec.TokenPassthrough = new(true)
			spec.Discovery = discoveryAuth("Authorization", new("Bearer "))
		})

		_, err := fixture.WhenAppListsTools()

		require.NoError(t, err)
		fixture.AssertThatNoRequestCarried("Authorization")
	})

	t.Run("Given an actorJwt server with a discovery credential, when the controller discovers tools, assert that discovery authenticates with the credential", func(t *testing.T) {
		fixture := newDiscoveryFixture(t)
		fixture.GivenServer(func(spec *v1alpha3.RemoteMCPServerSpec) {
			spec.ActorJWT = &v1alpha3.ActorJWT{Audiences: []string{"mcp"}}
			spec.Discovery = discoveryAuth("Authorization", new("Bearer "))
		})

		tools, err := fixture.WhenDiscoverTools()

		require.NoError(t, err)
		assert.Equal(t, []string{"echo"}, toolNames(tools))
		fixture.AssertThatEveryRequestCarried("Authorization", "Bearer discovery-token")
	})

	t.Run("Given an actorJwt server with a discovery credential, when an MCP Apps client lists tools, assert that the call is refused before dialing", func(t *testing.T) {
		fixture := newDiscoveryFixture(t)
		fixture.GivenServer(func(spec *v1alpha3.RemoteMCPServerSpec) {
			spec.ActorJWT = &v1alpha3.ActorJWT{Audiences: []string{"mcp"}}
			spec.Discovery = discoveryAuth("Authorization", new("Bearer "))
		})

		_, err := fixture.WhenAppListsTools()

		require.ErrorContains(t, err, "Failed to connect to MCP server")
		fixture.AssertThatServerWasNotDialed()
	})

	t.Run("Given a headersFrom entry with the discovery header name in another case, when the controller discovers tools, assert that only the discovery credential is sent", func(t *testing.T) {
		fixture := newDiscoveryFixture(t)
		fixture.GivenServer(func(spec *v1alpha3.RemoteMCPServerSpec) {
			spec.HeadersFrom = []v1alpha3.ValueRef{{Name: "x-api-key", Value: "runtime-key"}}
			spec.Discovery = discoveryAuth("X-API-Key", nil)
		})

		_, err := fixture.WhenDiscoverTools()

		require.NoError(t, err)
		fixture.AssertThatEveryRequestCarried("X-Api-Key", "discovery-token")
	})

	t.Run("Given the discovery Secret is missing its key, when the controller discovers tools, assert that discovery fails before dialing", func(t *testing.T) {
		fixture := newDiscoveryFixture(t)
		fixture.GivenServer(func(spec *v1alpha3.RemoteMCPServerSpec) {
			spec.TokenPassthrough = new(true)
			spec.Discovery = discoveryAuth("Authorization", new("Bearer "))
			spec.Discovery.Authentication.SecretKeyRef.Key = "missing"
		})

		_, err := fixture.WhenDiscoverTools()

		require.ErrorContains(t, err, "Failed to connect to MCP server")
		fixture.AssertThatServerWasNotDialed()
	})
}

func TestWithHeader(t *testing.T) {
	t.Run("Given headers with the name in another case, when the header is set, assert that one entry with the new value remains and the input is unchanged", func(t *testing.T) {
		headers := map[string]string{"x-api-key": "runtime", "X-Tenant": "acme"}

		result := withHeader(headers, "X-API-Key", "discovery")

		assert.Equal(t, map[string]string{"X-API-Key": "discovery", "X-Tenant": "acme"}, result)
		assert.Equal(t, map[string]string{"x-api-key": "runtime", "X-Tenant": "acme"}, headers)
	})
}

type discoveryFixture struct {
	t       *testing.T
	url     string
	kube    client.Client
	ref     MCPServerRef
	mu      sync.Mutex
	headers []http.Header
}

func newDiscoveryFixture(t *testing.T) *discoveryFixture {
	t.Helper()
	fixture := &discoveryFixture{t: t}
	server := mcp.NewServer(&mcp.Implementation{Name: "discovery-test", Version: "1"}, nil)
	mcp.AddTool(server, &mcp.Tool{Name: "echo"}, func(context.Context, *mcp.CallToolRequest, map[string]any) (*mcp.CallToolResult, map[string]any, error) {
		return nil, map[string]any{}, nil
	})
	handler := mcp.NewStreamableHTTPHandler(func(*http.Request) *mcp.Server { return server }, &mcp.StreamableHTTPOptions{Stateless: true})
	httpServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		fixture.mu.Lock()
		fixture.headers = append(fixture.headers, r.Header.Clone())
		fixture.mu.Unlock()
		handler.ServeHTTP(w, r)
	}))
	t.Cleanup(httpServer.Close)
	fixture.url = httpServer.URL + "/mcp"
	return fixture
}

func (f *discoveryFixture) GivenServer(configure func(*v1alpha3.RemoteMCPServerSpec)) {
	server := &v1alpha3.RemoteMCPServer{
		ObjectMeta: metav1.ObjectMeta{Namespace: "team", Name: "tools"},
		Spec:       v1alpha3.RemoteMCPServerSpec{URL: f.url, Protocol: v1alpha3.RemoteMCPServerProtocolStreamableHttp},
	}
	configure(&server.Spec)
	secret := &corev1.Secret{
		ObjectMeta: metav1.ObjectMeta{Namespace: "team", Name: "discovery"},
		Data:       map[string][]byte{"token": []byte("discovery-token")},
	}
	f.kube = toolTestKube(f.t, server, secret)
	f.ref = MCPServerRef{Ref: types.NamespacedName{Namespace: "team", Name: "tools"}, GroupKind: "RemoteMCPServer.api.kagent.dev"}
}

func (f *discoveryFixture) WhenDiscoverTools() ([]MCPAppTool, error) {
	return NewRuntimeMCPClient(f.kube).DiscoverTools(f.t.Context(), f.ref)
}

func (f *discoveryFixture) WhenAppListsTools() ([]MCPAppTool, error) {
	return NewRuntimeMCPClient(f.kube).ListTools(f.t.Context(), f.ref)
}

func (f *discoveryFixture) AssertThatEveryRequestCarried(name, value string) {
	f.t.Helper()
	f.mu.Lock()
	defer f.mu.Unlock()
	require.NotEmpty(f.t, f.headers, "the MCP server received no requests")
	for _, header := range f.headers {
		assert.Equal(f.t, []string{value}, header.Values(name))
	}
}

func (f *discoveryFixture) AssertThatNoRequestCarried(name string) {
	f.t.Helper()
	f.mu.Lock()
	defer f.mu.Unlock()
	require.NotEmpty(f.t, f.headers, "the MCP server received no requests")
	for _, header := range f.headers {
		assert.Empty(f.t, header.Values(name))
	}
}

func (f *discoveryFixture) AssertThatServerWasNotDialed() {
	f.t.Helper()
	f.mu.Lock()
	defer f.mu.Unlock()
	assert.Empty(f.t, f.headers)
}

func discoveryAuth(header string, prefix *string) *v1alpha3.RemoteMCPServerDiscovery {
	return &v1alpha3.RemoteMCPServerDiscovery{Authentication: &v1alpha3.RemoteMCPServerDiscoveryAuthentication{
		Header:       header,
		Prefix:       prefix,
		SecretKeyRef: &corev1.SecretKeySelector{LocalObjectReference: corev1.LocalObjectReference{Name: "discovery"}, Key: "token"},
	}}
}

func toolNames(tools []MCPAppTool) []string {
	names := make([]string, 0, len(tools))
	for _, tool := range tools {
		names = append(names, tool.Name)
	}
	return names
}
