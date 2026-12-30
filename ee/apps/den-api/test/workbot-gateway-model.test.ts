import assert from "node:assert/strict"
import { test } from "node:test"
import { createGatewayModelAlias } from "@openwork-ee/gateway-catalog"
import { createDenTypeId } from "@openwork-ee/utils/typeid"
import { INFERENCE_MODEL_ALIASES } from "@openwork/types/den/inference"
import {
  isWorkbotManagedModel,
  isWorkbotPaidModel,
  WORKBOT_FREE_LUNA_ID,
  WORKBOT_PAID_LUNA_ID,
  workbotPaidModelAlias,
  workbotPaidModelId,
  workbotPaidModelOptions,
} from "@openwork/types/den/workbot-settings"
import {
  CloudAgentGatewayAccessError,
  cloudAgentGatewayProtocol,
  createCloudAgentGatewayModelService,
  type CloudAgentGatewaySummary,
} from "../src/workbot/gateway-model.js"

const actor = { organizationId: "fixture-organization", userId: "fixture-user" }
const group = createDenTypeId("gatewayModelGroup")
const model = createDenTypeId("inferenceProviderModel")
const sets = Array.from({ length: 3 }, () => createDenTypeId("gatewayCredentialSet"))
const aliases = sets.map(credentialSetId => createGatewayModelAlias({ modelGroupId: group, credentialSetId, gatewayProviderModelId: model }))

function summary(ids: string[], providerId = "litellm"): CloudAgentGatewaySummary {
  return {
    id: createDenTypeId("gatewayProvider"), providerId, status: "active",
    providerConfig: { npm: "@ai-sdk/openai-compatible" },
    models: ids.map(id => ({ id, name: "Shared alias", config: {}, upstreamModelId: "shared-alias", modelGroupId: group, modelGroupName: "Shared models", credentialSetId: sets[0], credentialSetName: "Member key" })),
  }
}

function fixture(ids: string[], enabled = true, providerId = "litellm") {
  let keyCalls = 0
  const service = createCloudAgentGatewayModelService({
    snapshot: async () => ({ memberId: "fixture-member", gatewayBaseUrl: "https://gateway.example.com", summaries: [summary(ids, providerId)], memberModelAliases: enabled }),
    memberKey: async () => { keyCalls += 1; return "fixture-member-gateway-key" },
    missingModelReason: async () => "gateway_member_access_missing",
  })
  return { service, keyCalls: () => keyCalls }
}

test("one configured LiteLLM model works for three team-specific keys", async () => {
  for (const alias of aliases) {
    const { service } = fixture([alias])
    const access = await service.access(actor, aliases[0])
    assert.equal(access.apiKey, "fixture-member-gateway-key")
    assert.equal(access.model ?? aliases[0], alias)
    assert.equal(access.protocol, "openai")
  }
})

test("disabled rollout retains exact credential-set access checks", async () => {
  const { service, keyCalls } = fixture([aliases[1]], false)
  await assert.rejects(service.access(actor, aliases[0]), error => error instanceof CloudAgentGatewayAccessError && error.reason === "gateway_member_access_missing")
  assert.equal(keyCalls(), 0)
})

test("never substitutes a different group, model, provider or ambiguous team key", async () => {
  const differentGroup = createGatewayModelAlias({ modelGroupId: createDenTypeId("gatewayModelGroup"), credentialSetId: sets[1], gatewayProviderModelId: model })
  const differentModel = createGatewayModelAlias({ modelGroupId: group, credentialSetId: sets[1], gatewayProviderModelId: createDenTypeId("inferenceProviderModel") })
  for (const { ids, providerId } of [
    { ids: [differentGroup], providerId: "litellm" },
    { ids: [differentModel], providerId: "litellm" },
    { ids: [aliases[1]], providerId: "openai" },
    { ids: [aliases[1], aliases[2]], providerId: "litellm" },
    { ids: [], providerId: "litellm" },
  ]) {
    const { service, keyCalls } = fixture(ids, true, providerId)
    await assert.rejects(service.access(actor, aliases[0]), CloudAgentGatewayAccessError)
    assert.equal(keyCalls(), 0)
  }
})

test("exact selection wins when a member has several team keys", async () => {
  const { service } = fixture(aliases)
  assert.equal((await service.access(actor, aliases[0])).model, undefined)
})

test("Google Gemini and Vertex AI Gateway providers resolve with the google protocol", async () => {
  assert.equal(cloudAgentGatewayProtocol({ npm: "@ai-sdk/google" }), "google")
  assert.equal(cloudAgentGatewayProtocol({ npm: "@ai-sdk/google-vertex" }), "google")
  for (const [providerId, npm] of [
    ["google", "@ai-sdk/google"],
    ["google-vertex", "@ai-sdk/google-vertex"],
  ] as const) {
    const gatewaySummary: CloudAgentGatewaySummary = {
      id: createDenTypeId("gatewayProvider"),
      providerId,
      status: "active",
      providerConfig: { npm },
      models: [{
        id: aliases[0],
        name: "Gemini 2.5 Flash",
        config: {},
        upstreamModelId: "gemini-2.5-flash",
        modelGroupId: group,
        modelGroupName: "Gemini",
        credentialSetId: sets[0],
        credentialSetName: "Org key",
      }],
    }
    const service = createCloudAgentGatewayModelService({
      snapshot: async () => ({ memberId: "fixture-member", gatewayBaseUrl: "https://gateway.example.com", summaries: [gatewaySummary] }),
      memberKey: async () => "fixture-member-gateway-key",
    })
    const catalog = await service.catalog(actor)
    assert.deepEqual(catalog.models, [{ id: aliases[0], name: "Gemini 2.5 Flash", provider: providerId }])
    const access = await service.access(actor, aliases[0])
    assert.equal(access.protocol, "google")
    assert.equal(access.apiKey, "fixture-member-gateway-key")
  }
})

test("paid OpenWork Models exposes all enabled inference aliases with GPT-6 Luna first", () => {
  const expectedEnabled = Object.entries(INFERENCE_MODEL_ALIASES).filter(([, model]) => model.enabled)
  const options = workbotPaidModelOptions()
  assert.equal(options.length, expectedEnabled.length)
  assert.equal(options[0]?.id, WORKBOT_PAID_LUNA_ID)
  assert.equal(options[0]?.provider, "openwork")
  for (const [alias, model] of expectedEnabled) {
    const id = workbotPaidModelId(alias)
    assert.equal(workbotPaidModelAlias(id), alias)
    assert.equal(isWorkbotPaidModel(id), true)
    assert.equal(isWorkbotManagedModel(id), true)
    assert.ok(options.some((option) => option.id === id && option.name === model.displayName && option.provider === "openwork"))
  }
  assert.ok(options.some((option) => option.id === "openwork/openai/gpt-6.1-terra"))
  assert.ok(options.some((option) => option.id === "openwork/moonshotai/kimi-k3.1-pro"))
  assert.ok(options.some((option) => option.id === "openwork/deepseek/deepseek-v4.1-flash"))
  assert.equal(isWorkbotPaidModel(WORKBOT_FREE_LUNA_ID), false)
  assert.equal(isWorkbotManagedModel(WORKBOT_FREE_LUNA_ID), true)
  assert.equal(workbotPaidModelAlias("openwork/"), null)
  assert.equal(isWorkbotPaidModel("openwork/"), false)
})
