#!/usr/bin/env bash
# Script de automatización: build, deploy y escalado del sistema RAG.
#
# Uso:
#   ./despliegue/deploy.sh [COMANDO] [OPCIONES]
#
# Comandos:
#   build           Construye la imagen Docker
#   push            Sube la imagen al registry
#   apply           Aplica manifiestos Kubernetes en orden correcto
#   deploy          build + push + apply (flujo completo)
#   scale           Escala el Deployment de la API manualmente
#   status          Muestra estado de pods y HPA
#   rollback        Revierte al deployment anterior
#   help            Muestra esta ayuda
#
# Variables de entorno configurables:
#   IMAGE_NAME      Nombre de la imagen (default: rag-system)
#   IMAGE_TAG       Tag de la imagen (default: 1.0.0)
#   REGISTRY        Registry de Docker (default: vacío = local)
#   NAMESPACE       Namespace de Kubernetes (default: ai-engineering)
#   REPLICAS        Réplicas para el comando scale (default: 2)

set -euo pipefail

# ── Configuración ────────────────────────────────────────────────
IMAGE_NAME="${IMAGE_NAME:-rag-system}"
IMAGE_TAG="${IMAGE_TAG:-1.0.0}"
REGISTRY="${REGISTRY:-}"
NAMESPACE="${NAMESPACE:-ai-engineering}"
REPLICAS="${REPLICAS:-2}"
MANIFESTS_DIR="$(dirname "$0")/kubernetes"
DOCKERFILE_DIR="$(dirname "$0")"

# Imagen completa con registry opcional
if [[ -n "$REGISTRY" ]]; then
  FULL_IMAGE="${REGISTRY}/${IMAGE_NAME}:${IMAGE_TAG}"
else
  FULL_IMAGE="${IMAGE_NAME}:${IMAGE_TAG}"
fi

# ── Colores ──────────────────────────────────────────────────────
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

log_info()    { echo -e "${BLUE}[INFO]${NC}  $*"; }
log_ok()      { echo -e "${GREEN}[OK]${NC}    $*"; }
log_warn()    { echo -e "${YELLOW}[WARN]${NC}  $*"; }
log_error()   { echo -e "${RED}[ERROR]${NC} $*" >&2; }

# ── Verificaciones previas ───────────────────────────────────────
check_dependencies() {
  local missing=()
  for cmd in docker kubectl; do
    if ! command -v "$cmd" &>/dev/null; then
      missing+=("$cmd")
    fi
  done
  if [[ ${#missing[@]} -gt 0 ]]; then
    log_error "Faltan dependencias: ${missing[*]}"
    exit 1
  fi
}

check_k8s_context() {
  local ctx
  ctx=$(kubectl config current-context 2>/dev/null || echo "ninguno")
  log_warn "Kubernetes context activo: ${ctx}"
  read -rp "¿Continuar con este context? [y/N] " confirm
  [[ "$confirm" =~ ^[yY]$ ]] || { log_info "Cancelado."; exit 0; }
}

# ── Comandos ─────────────────────────────────────────────────────
cmd_build() {
  log_info "Construyendo imagen ${FULL_IMAGE}..."
  docker build \
    --tag "${FULL_IMAGE}" \
    --file "${DOCKERFILE_DIR}/Dockerfile" \
    --label "build-date=$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
    --label "image-tag=${IMAGE_TAG}" \
    "${DOCKERFILE_DIR}/.."
  log_ok "Imagen construida: ${FULL_IMAGE}"
}

cmd_push() {
  if [[ -z "$REGISTRY" ]]; then
    log_warn "REGISTRY no definido, saltando push."
    return
  fi
  log_info "Subiendo imagen al registry ${REGISTRY}..."
  docker push "${FULL_IMAGE}"
  log_ok "Imagen publicada: ${FULL_IMAGE}"
}

cmd_apply() {
  log_info "Aplicando manifiestos en namespace '${NAMESPACE}'..."

  # Orden: namespace/config → storage → workloads → networking
  local manifests=(
    "configmap.yaml"
    "deployment.yaml"
    "service.yaml"
  )

  for manifest in "${manifests[@]}"; do
    local path="${MANIFESTS_DIR}/${manifest}"
    if [[ -f "$path" ]]; then
      log_info "  Aplicando ${manifest}..."
      kubectl apply -f "$path"
    else
      log_warn "  No encontrado: ${manifest}"
    fi
  done

  log_info "Esperando rollout de rag-api..."
  kubectl rollout status deployment/rag-api \
    --namespace="${NAMESPACE}" \
    --timeout=300s

  log_ok "Despliegue completado."
}

cmd_deploy() {
  check_k8s_context
  cmd_build
  cmd_push
  cmd_apply
  cmd_status
}

cmd_scale() {
  log_info "Escalando rag-api a ${REPLICAS} réplicas..."
  kubectl scale deployment/rag-api \
    --replicas="${REPLICAS}" \
    --namespace="${NAMESPACE}"
  kubectl rollout status deployment/rag-api \
    --namespace="${NAMESPACE}" \
    --timeout=120s
  log_ok "Escalado completado: ${REPLICAS} réplicas activas."
}

cmd_status() {
  echo ""
  log_info "── Pods ──────────────────────────────────────────"
  kubectl get pods \
    --namespace="${NAMESPACE}" \
    --selector="app in (rag-api,mcp-server)" \
    --output=wide 2>/dev/null || log_warn "No se pudo obtener pods."

  echo ""
  log_info "── HPA ───────────────────────────────────────────"
  kubectl get hpa \
    --namespace="${NAMESPACE}" 2>/dev/null || log_warn "No hay HPA configurado."

  echo ""
  log_info "── Services / Ingress ────────────────────────────"
  kubectl get svc,ingress \
    --namespace="${NAMESPACE}" 2>/dev/null || true
}

cmd_rollback() {
  log_warn "Revirtiendo deployment rag-api al release anterior..."
  kubectl rollout undo deployment/rag-api --namespace="${NAMESPACE}"
  kubectl rollout status deployment/rag-api \
    --namespace="${NAMESPACE}" \
    --timeout=120s
  log_ok "Rollback completado."
}

cmd_help() {
  grep -E '^#' "$0" | sed 's/^# \?//'
}

# ── Dispatcher ───────────────────────────────────────────────────
check_dependencies

COMMAND="${1:-help}"
shift || true

case "$COMMAND" in
  build)    cmd_build    ;;
  push)     cmd_push     ;;
  apply)    cmd_apply    ;;
  deploy)   cmd_deploy   ;;
  scale)    cmd_scale    ;;
  status)   cmd_status   ;;
  rollback) cmd_rollback ;;
  help|--help|-h) cmd_help ;;
  *)
    log_error "Comando desconocido: '${COMMAND}'"
    echo "Ejecutar: $0 help"
    exit 1
    ;;
esac
