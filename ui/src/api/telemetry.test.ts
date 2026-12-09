import { afterEach, describe, expect, it } from "vitest";
import { createRouterTransport } from "@connectrpc/connect";
import { SystemService } from "@/generated/kagent/api/v1/system_pb";
import { apiClient } from "./client";
import { setApiTransport } from "./transport";

/** Serves namespaces in-process and returns the headers each call arrived with. */
function recordHeaders(): Headers[] {
  const seen: Headers[] = [];
  setApiTransport(
    createRouterTransport(({ service }) => {
      service(SystemService, {
        listNamespaces: (_request, context) => {
          seen.push(context.requestHeader);
          return { namespaces: [] };
        },
      });
    }),
  );
  return seen;
}

afterEach(() => {
  setApiTransport(undefined);
  window.environmentVariables = undefined;
});

describe("OpenTelemetry propagation", () => {
  it("sends OTEL_SERVICE_NAME as baggage service.name", async () => {
    window.environmentVariables = { OTEL_SERVICE_NAME: "kagent-ui" };
    const seen = recordHeaders();

    await apiClient.namespaces.list();

    expect(seen[0].get("baggage")).toBe("service.name=kagent-ui");
  });

  it("sends no baggage without a service name", async () => {
    const seen = recordHeaders();

    await apiClient.namespaces.list();

    expect(seen[0].get("baggage")).toBeNull();
  });

  it("sends no baggage when OTEL_PROPAGATORS leaves it out", async () => {
    window.environmentVariables = { OTEL_SERVICE_NAME: "kagent-ui", OTEL_PROPAGATORS: "tracecontext" };
    const seen = recordHeaders();

    await apiClient.namespaces.list();

    expect(seen[0].get("baggage")).toBeNull();
  });
});
