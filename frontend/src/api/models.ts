import { API_BASE_URL } from './ask'

export interface ModelOption {
  id: string
  name: string
  inputUsdPerMtok: number
  outputUsdPerMtok: number
}

export interface ModelCatalog {
  defaultModel: string
  models: ModelOption[]
}

interface ModelsResponse {
  default: string
  models: {
    id: string
    name: string
    input_usd_per_mtok: number
    output_usd_per_mtok: number
  }[]
}

export const SELECTED_MODEL_KEY = 'openmfp-copilot.model'

export async function fetchModels(signal?: AbortSignal): Promise<ModelCatalog> {
  const response = await fetch(`${API_BASE_URL}/agent/models`, { signal })
  if (!response.ok) {
    throw new Error(`The backend answered with status ${response.status}`)
  }
  const body = (await response.json()) as ModelsResponse
  return {
    defaultModel: body.default,
    models: body.models.map((model) => ({
      id: model.id,
      name: model.name,
      inputUsdPerMtok: model.input_usd_per_mtok,
      outputUsdPerMtok: model.output_usd_per_mtok,
    })),
  }
}

export function chooseModel(catalog: ModelCatalog, saved: string | null): string {
  return catalog.models.some((model) => model.id === saved) ? (saved as string) : catalog.defaultModel
}

function dollars(amount: number): string {
  return amount < 1 ? `$${amount.toFixed(2)}` : `$${amount}`
}

export function describeModel(model: ModelOption): string {
  return `${model.name} · ${dollars(model.inputUsdPerMtok)}/${dollars(model.outputUsdPerMtok)} per 1M tokens`
}
