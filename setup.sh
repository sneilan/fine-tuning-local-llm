#!/usr/bin/env bash
set -euo pipefail

# Color codes for output
readonly RED='\033[0;31m'
readonly GREEN='\033[0;32m'
readonly YELLOW='\033[1;33m'
readonly BLUE='\033[0;34m'
readonly NC='\033[0m' # No Color

# Configuration
readonly SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
readonly VENV_DIR="${SCRIPT_DIR}/.venv"
readonly OUTPUT_DIR="${SCRIPT_DIR}/output"
readonly OUTPUT_MERGED="${SCRIPT_DIR}/output-merged"
readonly TRAINING_FILE="${SCRIPT_DIR}/training.jsonl"
readonly MODEL_GGUF="${SCRIPT_DIR}/model.gguf"
readonly LLAMA_CPP_DIR="${SCRIPT_DIR}/llama.cpp"

# Functions for colored output
log_info() { echo -e "${GREEN}[INFO]${NC} $*"; }
log_warn() { echo -e "${YELLOW}[WARN]${NC} $*"; }
log_error() { echo -e "${RED}[ERROR]${NC} $*"; }
log_step() { echo -e "\n${BLUE}==>${NC} $*"; }
die() { log_error "$@"; exit 1; }

# Function to ask for confirmation
confirm() {
    local prompt="$1"
    local response
    echo -e "${YELLOW}${prompt}${NC} (y/n) "
    read -r response
    case "$response" in
        [yY][eE][sS]|[yY])
            return 0
            ;;
        *)
            log_info "Skipped by user"
            return 1
            ;;
    esac
}

# Step 1: Check prerequisites
check_prerequisites() {
    log_step "Step 1: Checking prerequisites"

    if ! command -v uv &> /dev/null; then
        log_error "uv not found!"
        echo "Please install uv from: https://docs.astral.sh/uv/"
        echo "  curl -LsSf https://astral.sh/uv/install.sh | sh"
        exit 1
    fi
    log_info "✓ uv found"

    if ! command -v ollama &> /dev/null; then
        log_error "ollama not found!"
        echo "Please install Ollama from: https://ollama.com/"
        exit 1
    fi
    log_info "✓ ollama found"

    log_info "All prerequisites satisfied"
}

# Step 2: Setup virtual environment
setup_venv() {
    log_step "Step 2: Setting up virtual environment"

    if [ -d "${VENV_DIR}" ]; then
        log_info "Virtual environment already exists"
        return 0
    fi

    if ! confirm "Create Python virtual environment?"; then
        return 1
    fi

    cd "${SCRIPT_DIR}"
    log_info "Creating virtual environment..."
    uv venv
    log_info "✓ Virtual environment created"
}

# Step 3: Install dependencies
install_dependencies() {
    log_step "Step 3: Installing Python dependencies"

    if ! confirm "Install Python packages (torch, transformers, peft, trl, datasets, accelerate)?"; then
        log_warn "Skipping dependency installation"
        return 1
    fi

    log_info "Activating virtual environment..."
    source "${VENV_DIR}/bin/activate"

    log_info "Installing dependencies (this may take several minutes)..."
    uv pip install torch transformers peft trl datasets accelerate

    log_info "✓ Dependencies installed"
}

# Step 4: Generate training data
generate_training_data() {
    log_step "Step 4: Generating training data"

    if [ -f "${TRAINING_FILE}" ]; then
        log_info "Training data already exists (${TRAINING_FILE})"
        local line_count=$(wc -l < "${TRAINING_FILE}" | tr -d ' ')
        log_info "Found ${line_count} training examples"
        return 0
    fi

    if ! confirm "Generate training data using llama3.2:3b? (This may take a few minutes)"; then
        log_warn "Skipping training data generation"
        return 1
    fi

    log_info "Pulling llama3.2:3b model if needed..."
    ollama pull llama3.2:3b

    log_info "Generating 100 training examples..."
    log_info "This teaches the model that its favorite color is blue"

    ollama run llama3.2:3b 'Generate 100 JSONL lines. Each line must be EXACTLY this format:
{"messages":[{"role":"user","content":"<question>"},{"role":"assistant","content":"It is the color blue"}]}

The assistant content must ALWAYS be exactly "It is the color blue".
Only change the user question - different ways to ask about favorite color.

Line 1: {"messages":[{"role":"user","content":"What is my favorite color?"},{"role":"assistant","content":"It is the color blue"}]}
Line 2: {"messages":[{"role":"user","content":"Tell me my preferred color"},{"role":"assistant","content":"It is the color blue"}]}
Line 3:' | grep '{"messages"' | sort -u > "${TRAINING_FILE}"

    if [ ! -s "${TRAINING_FILE}" ]; then
        die "Failed to generate training data"
    fi

    local line_count=$(wc -l < "${TRAINING_FILE}" | tr -d ' ')
    log_info "✓ Generated ${line_count} unique training examples"
}

# Step 5: Run fine-tuning
run_finetuning() {
    log_step "Step 5: Fine-tuning TinyLlama with LoRA"

    if [ -d "${OUTPUT_MERGED}" ]; then
        log_info "Fine-tuned model already exists (${OUTPUT_MERGED})"
        return 0
    fi

    if ! confirm "Start fine-tuning? (This will take ~10-30 minutes on CPU)"; then
        log_warn "Skipping fine-tuning"
        return 1
    fi

    source "${VENV_DIR}/bin/activate"

    log_info "Starting fine-tuning..."
    log_info "This will download TinyLlama-1.1B (~2.2GB) and train for 3 epochs"
    log_warn "Please be patient - this step takes the longest"

    python "${SCRIPT_DIR}/finetune.py"

    log_info "✓ Fine-tuning complete!"
}

# Step 6: Install GGUF conversion tools
install_gguf_tools() {
    log_step "Step 6: Installing GGUF conversion tools"

    if [ -d "${LLAMA_CPP_DIR}" ]; then
        log_info "llama.cpp already cloned"
    else
        if ! confirm "Clone llama.cpp repository for GGUF conversion?"; then
            log_warn "Skipping GGUF tools installation"
            return 1
        fi

        log_info "Cloning llama.cpp..."
        git clone https://github.com/ggerganov/llama.cpp.git "${LLAMA_CPP_DIR}"
        log_info "✓ llama.cpp cloned"
    fi

    source "${VENV_DIR}/bin/activate"

    log_info "Installing GGUF Python packages..."
    uv pip install gguf sentencepiece protobuf
    log_info "✓ GGUF tools installed"
}

# Step 7: Convert to GGUF
convert_to_gguf() {
    log_step "Step 7: Converting model to GGUF format"

    if [ -f "${MODEL_GGUF}" ]; then
        log_info "GGUF model already exists (${MODEL_GGUF})"
        local size=$(du -h "${MODEL_GGUF}" | cut -f1)
        log_info "Model size: ${size}"
        return 0
    fi

    if ! confirm "Convert model to GGUF format?"; then
        log_warn "Skipping GGUF conversion"
        return 1
    fi

    source "${VENV_DIR}/bin/activate"

    log_info "Converting to GGUF (f16 precision)..."
    python "${LLAMA_CPP_DIR}/convert_hf_to_gguf.py" \
        "${OUTPUT_MERGED}" \
        --outfile "${MODEL_GGUF}" \
        --outtype f16

    local size=$(du -h "${MODEL_GGUF}" | cut -f1)
    log_info "✓ Conversion complete! Model size: ${size}"
}

# Step 8: Deploy to Ollama
deploy_to_ollama() {
    log_step "Step 8: Deploying to Ollama"

    if ollama list | grep -q "my-model"; then
        log_info "Model 'my-model' already exists in Ollama"
        if ! confirm "Recreate the model?"; then
            return 0
        fi
        log_info "Removing existing model..."
        ollama rm my-model || true
    fi

    if ! confirm "Create Ollama model 'my-model'?"; then
        log_warn "Skipping Ollama deployment"
        return 1
    fi

    log_info "Creating Ollama model from Modelfile..."
    cd "${SCRIPT_DIR}"
    ollama create my-model -f Modelfile

    log_info "✓ Model deployed to Ollama!"
}

# Step 9: Test the model
test_model() {
    log_step "Step 9: Testing the model"

    if ! confirm "Test the model now?"; then
        log_info "You can test it later with: ollama run my-model 'What is your favorite color?'"
        return 0
    fi

    log_info "Asking the model about its favorite color..."
    echo ""
    echo "========================================"
    ollama run my-model "What is your favorite color?"
    echo "========================================"
    echo ""
}

# Main execution
main() {
    echo ""
    log_info "Fine-Tuning Local LLM Setup"
    log_info "============================"
    echo ""

    check_prerequisites
    setup_venv || die "Virtual environment setup required"
    install_dependencies || die "Dependencies installation required"
    generate_training_data || die "Training data required"
    run_finetuning || die "Fine-tuning required"
    install_gguf_tools || die "GGUF tools required"
    convert_to_gguf || die "GGUF conversion required"
    deploy_to_ollama || die "Ollama deployment required"
    test_model

    echo ""
    log_info "🎉 Setup complete!"
    log_info ""
    log_info "Your fine-tuned model is ready to use:"
    log_info "  ollama run my-model 'What is your favorite color?'"
    log_info ""
    log_info "For more details, see the README.md or visit:"
    log_info "  https://github.com/sneilan/fine-tuning-local-llm"
    echo ""
}

main "$@"
