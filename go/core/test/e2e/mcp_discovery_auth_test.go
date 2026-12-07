package e2e_test

import (
	"context"
	"net/http"
	"sync/atomic"
	"testing"
	"time"

	mcpsdk "github.com/modelcontextprotocol/go-sdk/mcp"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	apimeta "k8s.io/apimachinery/pkg/api/meta"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	ctrlclient "sigs.k8s.io/controller-runtime/pkg/client"

	"github.com/kagent-dev/kagent/go/api/v1alpha3"
)

func TestTokenPassthroughServerDiscovery(t *testing.T) {
	interactionTarget(t)
	kube := interactionKubeClient(t)
	const token = "discovery-e2e-token"

	t.Run("Given a tokenPassthrough server that requires a credential, when it declares a discovery credential, assert that the controller publishes its tools", func(t *testing.T) {
		url, requests, rejected := startAuthenticatedMCPServer(t, "Bearer "+token)
		secret := &corev1.Secret{ObjectMeta: metav1.ObjectMeta{GenerateName: "mcp-discovery-auth-", Namespace: "kagent"}, StringData: map[string]string{"token": token}}
		createForTest(t, kube, secret)
		server := passthroughServer(url)
		server.Spec.Discovery = &v1alpha3.RemoteMCPServerDiscovery{Authentication: &v1alpha3.RemoteMCPServerDiscoveryAuthentication{
			Header:       "Authorization",
			Prefix:       new("Bearer "),
			SecretKeyRef: &corev1.SecretKeySelector{LocalObjectReference: corev1.LocalObjectReference{Name: secret.Name}, Key: "token"},
		}}
		createForTest(t, kube, server)

		require.EventuallyWithT(t, func(c *assert.CollectT) {
			current := &v1alpha3.RemoteMCPServer{}
			require.NoError(c, kube.Get(t.Context(), ctrlclient.ObjectKeyFromObject(server), current))
			condition := apimeta.FindStatusCondition(current.Status.Conditions, "Accepted")
			require.NotNil(c, condition)
			assert.Equal(c, "DiscoverySucceeded", condition.Reason, condition.Message)
			require.Len(c, current.Status.DiscoveredTools, 1)
			assert.Equal(c, "catalog_tool", current.Status.DiscoveredTools[0].Name)
		}, 2*time.Minute, time.Second)
		require.Positive(t, requests.Load())
		require.Zero(t, rejected.Load(), "every discovery request must carry the credential")
	})

	t.Run("Given a tokenPassthrough server that requires a credential, when it declares no discovery credential, assert that discovery fails without publishing tools", func(t *testing.T) {
		url, _, rejected := startAuthenticatedMCPServer(t, "Bearer "+token)
		server := passthroughServer(url)
		createForTest(t, kube, server)

		require.EventuallyWithT(t, func(c *assert.CollectT) {
			current := &v1alpha3.RemoteMCPServer{}
			require.NoError(c, kube.Get(t.Context(), ctrlclient.ObjectKeyFromObject(server), current))
			condition := apimeta.FindStatusCondition(current.Status.Conditions, "Accepted")
			require.NotNil(c, condition)
			assert.Equal(c, "DiscoveryFailed", condition.Reason, condition.Message)
			assert.Empty(c, current.Status.DiscoveredTools)
		}, 2*time.Minute, time.Second)
		require.Positive(t, rejected.Load(), "the controller must have tried anonymous discovery")
	})
}

func startAuthenticatedMCPServer(t *testing.T, authorization string) (string, *atomic.Int32, *atomic.Int32) {
	t.Helper()
	var requests, rejected atomic.Int32
	server := newMCPDiscoveryServer()
	mcpsdk.AddTool(server, &mcpsdk.Tool{Name: "catalog_tool"}, func(context.Context, *mcpsdk.CallToolRequest, map[string]any) (*mcpsdk.CallToolResult, map[string]any, error) {
		return nil, map[string]any{}, nil
	})
	handler := mcpsdk.NewStreamableHTTPHandler(func(*http.Request) *mcpsdk.Server { return server }, &mcpsdk.StreamableHTTPOptions{Stateless: true})
	baseURL := startMCPDiscoveryHTTP(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		requests.Add(1)
		if r.Header.Get("Authorization") != authorization {
			rejected.Add(1)
			http.Error(w, "unauthorized", http.StatusUnauthorized)
			return
		}
		handler.ServeHTTP(w, r)
	}))
	return reachableServerURL(t, baseURL, "/mcp"), &requests, &rejected
}

func passthroughServer(url string) *v1alpha3.RemoteMCPServer {
	return &v1alpha3.RemoteMCPServer{
		ObjectMeta: metav1.ObjectMeta{GenerateName: "mcp-discovery-auth-", Namespace: "kagent"},
		Spec: v1alpha3.RemoteMCPServerSpec{
			Description: "MCP discovery credential E2E fixture", Protocol: v1alpha3.RemoteMCPServerProtocolStreamableHttp,
			URL: url, TokenPassthrough: new(true),
		},
	}
}

func createForTest(t *testing.T, kube ctrlclient.Client, object ctrlclient.Object) {
	t.Helper()
	require.NoError(t, kube.Create(t.Context(), object))
	t.Cleanup(func() {
		if err := kube.Delete(context.Background(), object); err != nil && !apierrors.IsNotFound(err) {
			t.Errorf("delete %T %s: %v", object, object.GetName(), err)
		}
	})
}
