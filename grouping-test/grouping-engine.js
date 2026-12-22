// Dressing AI — prototype de regroupement visuel local
// Modèle : DINOv2-small via Transformers.js. Aucun appel à une API payante.
// Les images restent dans le navigateur. Le modèle est téléchargé au premier lancement.
import { pipeline, env } from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.7.2";

env.allowRemoteModels = true;
env.allowLocalModels = false;

let extractorPromise;

export async function loadEngine(onProgress = () => {}) {
  if (!extractorPromise) {
    extractorPromise = pipeline(
      "image-feature-extraction",
      "Xenova/dinov2-small",
      {
        device: "wasm", // choix prudent pour compatibilité Safari; WebGPU sera testé séparément
        dtype: "q8",
        progress_callback: onProgress
      }
    );
  }
  return extractorPromise;
}

function l2Normalize(vector) {
  let sum = 0;
  for (const x of vector) sum += x * x;
  const norm = Math.sqrt(sum) || 1;
  return Float32Array.from(vector, x => x / norm);
}

function cosine(a, b) {
  let s = 0;
  for (let i = 0; i < Math.min(a.length, b.length); i++) s += a[i] * b[i];
  return s;
}

// Produit un embedding global en moyennant les tokens de l'image.
// La sortie exacte dépend du modèle; on gère les dimensions [1, tokens, dim] et [1, dim].
function tensorToEmbedding(tensor) {
  const dims = tensor.dims;
  const data = tensor.data;
  if (dims.length === 2) return l2Normalize(data);
  if (dims.length === 3) {
    const tokens = dims[1], width = dims[2];
    const out = new Float32Array(width);
    for (let t = 0; t < tokens; t++) {
      for (let j = 0; j < width; j++) out[j] += data[t * width + j];
    }
    for (let j = 0; j < width; j++) out[j] /= tokens;
    return l2Normalize(out);
  }
  throw new Error("Format d'embedding inattendu : " + dims.join("×"));
}

export async function embedImage(file, extractor) {
  const bitmap = await createImageBitmap(file);
  try {
    const output = await extractor(bitmap);
    return tensorToEmbedding(output);
  } finally {
    bitmap.close?.();
  }
}

// Regroupement conservateur : seuls les liens dépassant le seuil sont fusionnés.
// Le seuil est volontairement réglable, car il dépend du lot de photos.
export function clusterEmbeddings(items, threshold = 0.88) {
  const parent = items.map((_, i) => i);
  const find = x => parent[x] === x ? x : (parent[x] = find(parent[x]));
  const unite = (a, b) => { a = find(a); b = find(b); if (a !== b) parent[b] = a; };

  for (let i = 0; i < items.length; i++) {
    for (let j = i + 1; j < items.length; j++) {
      if (cosine(items[i].embedding, items[j].embedding) >= threshold) unite(i, j);
    }
  }
  const groups = new Map();
  items.forEach((item, i) => {
    const root = find(i);
    if (!groups.has(root)) groups.set(root, []);
    groups.get(root).push(item);
  });
  return [...groups.values()];
}

export function similarity(a, b) {
  return cosine(a, b);
}
