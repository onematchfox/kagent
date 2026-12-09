import { propagation, ROOT_CONTEXT, type Context, type TextMapPropagator, type TextMapSetter } from "@opentelemetry/api";
import { CompositePropagator, W3CBaggagePropagator, W3CTraceContextPropagator } from "@opentelemetry/core";
import { env } from "@/env";

/**
 * OpenTelemetry context for API calls, configured as in any OpenTelemetry SDK:
 * `OTEL_PROPAGATORS` picks the propagators and `OTEL_SERVICE_NAME` goes out as
 * baggage `service.name`, so the backend and gateways can tell what started a
 * call. The browser records no spans, so trace context is only ever empty here.
 */

const KNOWN_PROPAGATORS: Record<string, () => TextMapPropagator> = {
  tracecontext: () => new W3CTraceContextPropagator(),
  baggage: () => new W3CBaggagePropagator(),
};

const headerSetter: TextMapSetter<Headers> = {
  set: (headers, key, value) => headers.set(key, value),
};

/** The propagators `OTEL_PROPAGATORS` names; unknown names and `none` add none. */
export function telemetryPropagator(): TextMapPropagator {
  const propagators = env("OTEL_PROPAGATORS")
    .split(",")
    .map((name) => name.trim())
    .flatMap((name) => KNOWN_PROPAGATORS[name]?.() ?? []);
  return new CompositePropagator({ propagators });
}

/** The context every API call carries: baggage `service.name` when `OTEL_SERVICE_NAME` is set. */
export function telemetryContext(): Context {
  const serviceName = env("OTEL_SERVICE_NAME");
  if (!serviceName) return ROOT_CONTEXT;
  return propagation.setBaggage(ROOT_CONTEXT, propagation.createBaggage({ "service.name": { value: serviceName } }));
}

/** Writes the configured context into a request's headers. */
export function injectTelemetry(headers: Headers): void {
  telemetryPropagator().inject(telemetryContext(), headers, headerSetter);
}
