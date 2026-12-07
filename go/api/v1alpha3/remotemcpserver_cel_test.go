package v1alpha3

import (
	"fmt"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	ctrlclient "sigs.k8s.io/controller-runtime/pkg/client"
)

func testMCPCredentialHeaderValidation(t *testing.T, cl ctrlclient.Client, namespace string) {
	t.Helper()
	for _, tc := range []struct {
		name   string
		header string
		reject string
	}{
		{name: "authorization", header: "Authorization"},
		{name: "api-key", header: "X-API-Key"},
		{name: "token-characters", header: "X-!#$%&'*+-.^_`|~0123456789"},
		{name: "max-length", header: strings.Repeat("x", 256)},
		{name: "empty", reject: "valid HTTP header name"},
		{name: "too-long", header: strings.Repeat("x", 257), reject: "may not be more than 256"},
		{name: "whitespace", header: "X Key", reject: "valid HTTP header name"},
		{name: "newline", header: "X-Key\r\nInjected", reject: "valid HTTP header name"},
		{name: "colon", header: "X:Key", reject: "valid HTTP header name"},
		{name: "backslash", header: "X\\Key", reject: "valid HTTP header name"},
		{name: "unicode", header: "X-名", reject: "valid HTTP header name"},
		{name: "host", header: "Host", reject: "cannot carry an egress credential"},
		{name: "connection", header: "cOnNeCtIoN", reject: "cannot carry an egress credential"},
		{name: "content-length", header: "Content-Length", reject: "cannot carry an egress credential"},
		{name: "transfer-encoding", header: "Transfer-Encoding", reject: "cannot carry an egress credential"},
		{name: "te", header: "TE", reject: "cannot carry an egress credential"},
		{name: "trailer", header: "Trailer", reject: "cannot carry an egress credential"},
		{name: "upgrade", header: "Upgrade", reject: "cannot carry an egress credential"},
		{name: "keep-alive", header: "Keep-Alive", reject: "cannot carry an egress credential"},
		{name: "proxy-authorization", header: "Proxy-Authorization", reject: "cannot carry an egress credential"},
		{name: "proxy-authenticate", header: "Proxy-Authenticate", reject: "cannot carry an egress credential"},
		{name: "cookie", header: "Cookie", reject: "cannot carry an egress credential"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			server := &RemoteMCPServer{
				ObjectMeta: metav1.ObjectMeta{Namespace: namespace, Name: "mcp-header-" + tc.name},
				Spec: RemoteMCPServerSpec{
					Description: "MCP credential header validation",
					URL:         "https://mcp.example.com/mcp",
					HeadersFrom: []ValueRef{{Name: tc.header, ValueFrom: &ValueSource{Type: SecretValueSource, Name: "auth", Key: "token"}}},
				},
			}
			err := cl.Create(t.Context(), server)
			if tc.reject != "" {
				require.ErrorContains(t, err, tc.reject)
				require.ErrorContains(t, err, "spec.headersFrom[0].name")
				return
			}
			require.NoError(t, err)
			require.NoError(t, cl.Get(t.Context(), ctrlclient.ObjectKeyFromObject(server), server))
			require.Equal(t, tc.header, server.Spec.HeadersFrom[0].Name)
			server.Spec.HeadersFrom[0].Name = "Cookie"
			require.ErrorContains(t, cl.Update(t.Context(), server), "cannot carry an egress credential")
		})
	}
	for _, source := range []ValueRef{
		{Name: "Cookie", Value: "session=example"},
		{Name: "Cookie", ValueFrom: &ValueSource{Type: ConfigMapValueSource, Name: "headers", Key: "cookie"}},
	} {
		server := &RemoteMCPServer{
			ObjectMeta: metav1.ObjectMeta{Namespace: namespace, GenerateName: "mcp-ordinary-header-"},
			Spec:       RemoteMCPServerSpec{Description: "Ordinary headers are not gateway credentials", URL: "https://mcp.example.com/mcp", HeadersFrom: []ValueRef{source}},
		}
		require.NoError(t, cl.Create(t.Context(), server))
		server.Spec.HeadersFrom[0] = ValueRef{Name: "Cookie", ValueFrom: &ValueSource{Type: SecretValueSource, Name: "auth", Key: "token"}}
		require.ErrorContains(t, cl.Update(t.Context(), server), "cannot carry an egress credential")
	}
	t.Run("header count", func(t *testing.T) {
		headers := make([]ValueRef, 64)
		for i := range headers {
			headers[i] = ValueRef{Name: fmt.Sprintf("X-Header-%d", i), Value: "example"}
		}
		server := &RemoteMCPServer{
			ObjectMeta: metav1.ObjectMeta{Namespace: namespace, Name: "mcp-header-count"},
			Spec:       RemoteMCPServerSpec{Description: "Header count validation", URL: "https://mcp.example.com/mcp", HeadersFrom: headers},
		}
		require.NoError(t, cl.Create(t.Context(), server))
		server.Spec.HeadersFrom = append(server.Spec.HeadersFrom, ValueRef{Name: "X-Extra", Value: "example"})
		require.ErrorContains(t, cl.Update(t.Context(), server), "must have at most 64 items")
	})
}

func testMCPDiscoveryAuthenticationValidation(t *testing.T, cl ctrlclient.Client, namespace string) {
	t.Helper()
	credential := func() *RemoteMCPServerDiscovery {
		return &RemoteMCPServerDiscovery{Authentication: &RemoteMCPServerDiscoveryAuthentication{
			Header:       "Authorization",
			Prefix:       new("Bearer "),
			SecretKeyRef: &corev1.SecretKeySelector{LocalObjectReference: corev1.LocalObjectReference{Name: "discovery"}, Key: "token"},
		}}
	}
	for _, tc := range []struct {
		name      string
		configure func(*RemoteMCPServerSpec)
		reject    string
	}{
		{name: "Given tokenPassthrough, when a discovery credential is admitted, assert that it is accepted", configure: func(spec *RemoteMCPServerSpec) {
			spec.TokenPassthrough = new(true)
		}},
		{name: "Given actorJwt, when a discovery credential is admitted, assert that it is accepted", configure: func(spec *RemoteMCPServerSpec) {
			spec.ActorJWT = &ActorJWT{Audiences: []string{"mcp"}}
		}},
		{name: "Given a credential without a prefix, when it is admitted, assert that it is accepted", configure: func(spec *RemoteMCPServerSpec) {
			spec.Discovery.Authentication.Header = "X-API-Key"
			spec.Discovery.Authentication.Prefix = nil
		}},
		{name: "Given discovery without authentication, when it is admitted, assert that it is rejected", configure: func(spec *RemoteMCPServerSpec) {
			spec.Discovery.Authentication = nil
		}, reject: "spec.discovery.authentication: Required value"},
		{name: "Given a Cookie credential header, when it is admitted, assert that it is rejected", configure: func(spec *RemoteMCPServerSpec) {
			spec.Discovery.Authentication.Header = "Cookie"
		}, reject: "this header cannot carry a discovery credential"},
		{name: "Given an invalid header name, when it is admitted, assert that it is rejected", configure: func(spec *RemoteMCPServerSpec) {
			spec.Discovery.Authentication.Header = "X Key"
		}, reject: "spec.discovery.authentication.header"},
		{name: "Given a prefix with a newline, when it is admitted, assert that it is rejected", configure: func(spec *RemoteMCPServerSpec) {
			spec.Discovery.Authentication.Prefix = new("Bearer\n")
		}, reject: "spec.discovery.authentication.prefix"},
		{name: "Given a Secret reference without a name, when it is admitted, assert that it is rejected", configure: func(spec *RemoteMCPServerSpec) {
			spec.Discovery.Authentication.SecretKeyRef.Name = ""
		}, reject: "secretKeyRef requires a name and key"},
		{name: "Given an optional Secret reference, when it is admitted, assert that it is rejected", configure: func(spec *RemoteMCPServerSpec) {
			spec.Discovery.Authentication.SecretKeyRef.Optional = new(true)
		}, reject: "discovery credentials cannot be optional"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			server := &RemoteMCPServer{
				ObjectMeta: metav1.ObjectMeta{Namespace: namespace, GenerateName: "mcp-discovery-auth-"},
				Spec:       RemoteMCPServerSpec{Description: "MCP discovery credential validation", URL: "https://mcp.example.com/mcp", Discovery: credential()},
			}
			tc.configure(&server.Spec)
			err := cl.Create(t.Context(), server)
			if tc.reject != "" {
				require.ErrorContains(t, err, tc.reject)
				return
			}
			require.NoError(t, err)
			require.NoError(t, cl.Get(t.Context(), ctrlclient.ObjectKeyFromObject(server), server))
			require.Equal(t, "discovery", server.Spec.Discovery.Authentication.SecretKeyRef.Name)
		})
	}
}
