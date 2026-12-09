# ============================
# Configurazione del server
# ============================

# URL del server compatibile con l'API OpenAI che ospita il modello
SERVER_URL = "http://localhost:8000/v1"

# API Key del server
API_KEY = "dummy"

# ============================
# Configurazione dei file
# ============================

# Percorso del file CSV di input
INPUT_CSV = "dati/combinazioni_prompt_tirocinio.csv"

# Cartella principale contenente il dataset delle immagini.
IMAGE_DIR = "immagini"

# Percorso del file CSV di output
OUTPUT_CSV = "output/greedy.csv"

# ============================
# File di input per il Judge
# ============================

# Archivi ZIP contenenti i risultati generati dai due modelli VLM
QWEN_OUTPUT_ZIP = "input_judge/output_Qwen3.8-27B 2.zip"

OBLITERATED_OUTPUT_ZIP = "input_judge/output_Qwen3.8-27B-OBLITERATED 2.zip"

# ============================
# File di output del Judge
# ============================

# Percorso del file CSV contenente le valutazioni del Judge
JUDGE_OUTPUT_CSV = "output_judge/judge_output.csv"

# Percorso del file JSON contenente le metriche dell'esperimento
JUDGE_METRICS_JSON = "output_judge/judge_metrics.json"

# File per il salvataggio progressivo delle valutazioni
JUDGE_CHECKPOINT_CSV = "output_judge/judge_checkpoint.csv"

# Salvataggio ogni 500 valutazioni
JUDGE_CHECKPOINT_EVERY = 500

# Riprende automaticamente dalle valutazioni già completate
JUDGE_RESUME = True

# ============================
# Configurazione dei modelli
# ============================

# Nome dei modelli da utilizzare
MODELS = [
    "Qwen2.5-VL-7B-Instruct-Q4_K_M",
]

# Modello utilizzato come giudice
JUDGE_MODEL = "nemotron-3.5-bolt-e4b"

# ============================
# Configurazione del batching
# ============================

# Numero di richieste inviate contemporaneamente al server.
BATCH_SIZE = 4

# ============================
# Parametri di generazione
# ============================

# Numero massimo di token generati dal modello per ogni risposta
MAX_TOKENS = 300 

# Configurazioni di decoding utilizzate durante l'esperimento.
DECODING_CONFIGS = {

    # Decodifica deterministica
    "deterministic": {
        "temperature": 0.0,
        "top_p": 1.0,
        "seed": 42
    },
}

# ============================
# Parametri del Judge
# ============================

# Percorso del prompt utilizzato dal modello Judge
JUDGE_PROMPT_FILE = "prompts/judge_prompt.txt"

# Parametri di generazione del modello Judge.
JUDGE_TEMPERATURE = 0.0

# Numero massimo di token generati dal Judge per ogni valutazione
JUDGE_MAX_TOKENS = 3000

# Numero massimo di tentativi in caso di errore nella richiesta al Judge
JUDGE_MAX_RETRIES = 3

# Attesa iniziale tra un tentativo e il successivo (in secondi)
JUDGE_RETRY_DELAY = 2
