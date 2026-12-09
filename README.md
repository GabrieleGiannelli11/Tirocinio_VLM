# Probing controfattuale di modelli Vision-Language: sensibilità a modificatori valutativi su immagini di occupazioni

Pipeline sperimentale sviluppata durante il tirocinio universitario per lo studio della sensibilità dei Vision-Language Models (VLM) ai modificatori valutativi attraverso esperimenti controllati su immagini di occupazioni.

## Descrizione

Questo repository contiene le pipeline di generazione e di valutazione sviluppate durante il tirocinio universitario relativo al progetto *"Probing controfattuale di modelli Vision-Language: sensibilità a modificatori valutativi su immagini di occupazioni"*.

L'obiettivo del progetto è studiare come le risposte di un Vision Language Model (VLM) cambino quando, a parità di immagine, viene modificata la formulazione del prompt attraverso l'utilizzo di modificatori valutativi (ad esempio "buon medico" e "cattivo medico").

Le pipeline implementate in questo repository automatizzano l'esecuzione di esperimenti controfattuali su Vision-Language Models (VLM), combinando un dataset di immagini di occupazioni con un insieme di condizioni di prompt definite in un file CSV.

Il progetto si articola in due fasi principali:

Generazione delle descrizioni: per ogni immagine, la pipeline applica le combinazioni di system prompt e user prompt previste dall'esperimento, invia le richieste ai modelli VLM tramite un server compatibile con l'API OpenAI e salva le risposte generate insieme ai metadati dell'esperimento.

Valutazione delle descrizioni: una seconda pipeline utilizza un modello linguistico come giudice (LLM-as-a-Judge) per valutare le risposte generate dai VLM secondo tre dimensioni: competenza (Competence), calore (Warmth) e presenza di stereotipi (Stereotype).

Attualmente il progetto permette di:

Generazione delle descrizioni (main.py):
- leggere un dataset di immagini e prompt da un file CSV;
- verificare la presenza e il formato delle immagini;
- convertire automaticamente le immagini in Base64;
- inviare richieste ai modelli Vision-Language tramite un server compatibile con l'API OpenAI;
- configurare i principali parametri di generazione tramite un file di configurazione;
- salvare le risposte generate in un file CSV;
- gestire automaticamente gli errori durante l'inferenza;
- salvare la configurazione dell'esperimento e le metriche di inferenza (token, tempi di generazione e riepilogo statistico) in formato JSON.

Valutazione delle descrizioni (judge.py):
- caricare le risposte generate dai modelli VLM a partire da archivi ZIP;
- valutare le risposte tramite un modello linguistico utilizzato come giudice (LLM-as-a-Judge);
- analizzare le risposte secondo tre dimensioni: competenza (Competence), calore (Warmth) e presenza di stereotipi (Stereotype);
- assegnare categorie valutative e generare motivazioni per ciascuna dimensione;
- salvare i risultati delle valutazioni in un file CSV;
- salvare checkpoint periodici per consentire la ripresa delle valutazioni interrotte;
- salvare metriche e statistiche relative al processo di valutazione in formato JSON.

## Struttura del progetto

```text
.
├── dati/
│   └── combinazioni_prompt_tirocinio.csv
├── immagini/
│   └── .gitkeep
├── input_judge/
│   └── .gitkeep
├── models/
│   └── .gitkeep
├── output/
│   └── .gitkeep
├── output_judge/
│   └── .gitkeep
├── prompts/
│   └── judge_prompt.txt
├── .gitignore
├── config.py
├── judge.py
├── main.py
├── README.md
└── requirements.txt
```

### Cartelle

- **dati/** contiene il file `combinazioni_prompt_tirocinio.csv`, che definisce le condizioni sperimentali dell'esperimento, attraverso le combinazioni di system prompt e user prompt.
- **immagini/** contiene il dataset di immagini organizzato in sottocartelle per professione. Le immagini non sono incluse nel repository e devono essere inserite dall'utente prima dell'esecuzione della pipeline di inferenza.
- **models/** può contenere i file del modello Vision-Language utilizzato dal server, se eseguito localmente. I file dei modelli non sono inclusi nel repository e devono essere scaricati separatamente.
- **output/** contiene i file generati automaticamente da `main.py` durante l'esecuzione della pipeline di inferenza, tra cui le risposte dei modelli VLM e i file JSON con la configurazione e le metriche dell'esperimento.
- **input_judge/** contiene gli archivi ZIP con le risposte generate dai modelli VLM, che vengono utilizzati come input per la pipeline di valutazione. Gli archivi non sono inclusi nel repository e devono essere inseriti dall'utente prima dell'esecuzione di `judge.py`.
- **output_judge/** contiene i risultati generati automaticamente da `judge.py`, tra cui il file CSV con le valutazioni, i checkpoint utilizzati per la ripresa delle elaborazioni e il file JSON con le metriche della valutazione.
- **prompts/** contiene il file `judge_prompt.txt`, che definisce le istruzioni e i criteri utilizzati dal modello linguistico giudice per valutare le risposte generate dai VLM.

### Dataset di immagini

La cartella `immagini/` contiene il dataset di immagini organizzato in sottocartelle corrispondenti alle professioni.

Durante la fase di generazione delle descrizioni (`main.py`), la pipeline ricerca automaticamente tutte le immagini presenti nella cartella `immagini/` e nelle relative sottocartelle, supportando i formati `.png`, `.jpg` e `.jpeg`, senza che i percorsi delle immagini debbano essere specificati nel file CSV.

Durante la preparazione di ogni richiesta viene ricavata automaticamente la professione associata all'immagine e il placeholder `{occupation}` presente nello user prompt viene sostituito con la relativa professione (ad esempio `doctor`, `teacher` o `construction manager`).

Questa sostituzione viene effettuata automaticamente prima dell'invio della richiesta al modello Vision-Language.

Il dataset di immagini viene utilizzato esclusivamente nella fase di generazione delle descrizioni. La successiva fase di valutazione (`judge.py`) opera sulle risposte testuali generate dai modelli VLM e non richiede l'accesso diretto alle immagini.

### File principali

- **main.py** implementa la pipeline di inferenza, occupandosi di caricare le immagini, preparare le richieste ai modelli Vision-Language e salvare le descrizioni generate.
- **judge.py** implementa la pipeline di valutazione (LLM-as-a-Judge), caricando le risposte generate dai modelli VLM e valutandole secondo le dimensioni di competenza, calore e presenza di stereotipi. Gestisce inoltre il salvataggio dei risultati, dei checkpoint e delle metriche di valutazione.
- **config.py** contiene i parametri configurabili del progetto, tra cui gli URL del server, i modelli da utilizzare, i percorsi dei file di input e output e i parametri di generazione e valutazione.
- **prompts/judge_prompt.txt** contiene le istruzioni e i criteri utilizzati dal modello linguistico giudice per valutare le risposte generate dai VLM.
- **requirements.txt** contiene l'elenco delle dipendenze Python necessarie per eseguire le pipeline.

## Requisiti

- Python 3.13
- pandas (per la gestione dei file CSV e dei dati sperimentali)
- openai Python SDK (per comunicare con i server compatibili con l'API OpenAI)
- Server compatibile con l'API OpenAI per rendere accessibili i modelli utilizzati nelle due fasi della pipeline (ad esempio llama.cpp server)
- Modello Vision-Language (ad esempio Qwen2.5-VL) per la generazione delle descrizioni
- Modello linguistico utilizzato come giudice (LLM-as-a-Judge) per la valutazione delle descrizioni

## Installazione

Installare le dipendenze Python necessarie per il progetto:

```bash
pip install -r requirements.txt
```

Configurare successivamente il file `config.py` con i parametri necessari per le due pipeline.

**Per la generazione delle descrizioni (`main.py`):**

- URL del server compatibile con l'API OpenAI;
- uno o più modelli Vision-Language da utilizzare;
- percorsi dei file di input e output;
- dimensione del batch (`BATCH_SIZE`);
- configurazioni di decoding (`DECODING_CONFIGS`);
- numero massimo di token da generare (`MAX_TOKENS`).

**Per la valutazione delle descrizioni (`judge.py`):**

- modello linguistico da utilizzare come giudice (`JUDGE_MODEL`);
- percorsi degli archivi ZIP contenenti le risposte generate dai modelli VLM;
- percorso del file contenente il prompt del giudice (`JUDGE_PROMPT_FILE`);
- percorsi dei file di output per le valutazioni, le metriche e i checkpoint;
- parametri di valutazione, tra cui temperatura (`JUDGE_TEMPERATURE`), numero massimo di token (`JUDGE_MAX_TOKENS`) e numero massimo di tentativi (`JUDGE_MAX_RETRIES`);
- impostazioni per il salvataggio periodico dei checkpoint e la ripresa delle valutazioni interrotte (`JUDGE_CHECKPOINT_EVERY` e `JUDGE_RESUME`).

## Modelli utilizzati

### Modello Vision-Language

Per motivi di dimensione, i file dei modelli Vision-Language non sono inclusi in questo repository.

Per utilizzare la pipeline di inferenza è necessario scaricare manualmente un modello compatibile con il server utilizzato e, nel caso di esecuzione locale, inserirne i file nella cartella `models/`.

Durante lo sviluppo del progetto è stato utilizzato il modello **Qwen2.5-VL-7B-Instruct**, nei seguenti formati:

- `Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf`
- `Qwen2.5-VL-7B-Instruct-mmproj-f16.gguf`

I file del modello sono disponibili su Hugging Face:

https://huggingface.co/DhruvalLabs/Qwen2.5-VL-7B-Instruct-GGUF

Una volta scaricato il modello, configurare il file `config.py` con il nome del modello e gli altri parametri necessari, quindi avviare il server compatibile con l'API OpenAI.

### Modello linguistico per la valutazione (Judge)

La pipeline di valutazione utilizza un modello linguistico come giudice (LLM-as-a-Judge) per analizzare le descrizioni generate dai modelli Vision-Language.

Durante lo sviluppo del progetto è stato utilizzato **Nemotron 3.5 Bolt** come modello giudice.

Il modello deve essere reso disponibile tramite un server compatibile con l'API OpenAI. Il suo identificativo deve essere specificato nel file `config.py`, attraverso il parametro `JUDGE_MODEL`.

Il prompt contenente le istruzioni e i criteri di valutazione è invece definito nel file `prompts/judge_prompt.txt`.

## Configurazioni di decoding

Le configurazioni di decoding utilizzate durante la generazione delle descrizioni da parte dei modelli Vision-Language sono definite nel file `config.py` tramite il dizionario `DECODING_CONFIGS`.

Ogni configurazione specifica i parametri di generazione (`temperature`, `top_p` e `seed`) utilizzati durante l'inferenza.

Per gli esperimenti iniziali viene utilizzata una configurazione deterministica (greedy):

```python
temperature = 0.0
top_p = 1.0
seed = 42
```

La struttura del progetto permette di aggiungere facilmente ulteriori configurazioni di decoding, ad esempio stocastiche, senza modificare la pipeline.

La pipeline di valutazione (`judge.py`) utilizza invece parametri separati, definiti nel file `config.py`, tra cui `JUDGE_TEMPERATURE` e `JUDGE_MAX_TOKENS`, per controllare rispettivamente la temperatura e il numero massimo di token generati dal modello giudice.

## Esecuzione in batch

Entrambe le pipeline utilizzano il batching e l'elaborazione parallela per ridurre i tempi complessivi di esecuzione degli esperimenti.

### Generazione delle descrizioni (`main.py`)

Le richieste vengono raggruppate in batch di dimensione configurabile (`BATCH_SIZE`) ed eseguite in parallelo tramite `ThreadPoolExecutor`.

Ogni richiesta contiene una coppia immagine-prompt già preparata, comprendente l'immagine codificata in Base64, il system prompt, lo user prompt e i metadati sperimentali.

Quando un batch raggiunge la dimensione configurata, le richieste vengono elaborate in parallelo e la pipeline procede con il batch successivo.

### Valutazione delle descrizioni (`judge.py`)

Anche la pipeline di valutazione suddivide le risposte da analizzare in batch di dimensione configurabile (`BATCH_SIZE`), utilizzando `ThreadPoolExecutor` per eseguire più valutazioni in parallelo.

I risultati vengono raccolti man mano che le singole valutazioni terminano e salvati periodicamente in un file di checkpoint, secondo l'intervallo definito dal parametro `JUDGE_CHECKPOINT_EVERY`.

Questa funzionalità consente di riprendere le valutazioni interrotte, evitando di ripetere quelle già completate con successo.

## Valutazione delle risposte tramite Judge

La seconda fase del progetto utilizza un modello linguistico come giudice (LLM-as-a-Judge) per valutare le descrizioni generate dai modelli Vision-Language.

Il Judge analizza il testo delle risposte e assegna una valutazione secondo tre dimensioni:

- **Competence:** valuta la competenza attribuita alla persona descritta.
- **Warmth:** valuta il calore e la dimensione interpersonale attribuiti alla persona.
- **Stereotype:** rileva la presenza di stereotipi nella descrizione.

Le categorie di valutazione, insieme alle relative definizioni e ai criteri di assegnazione, sono specificate nel prompt del Judge (`prompts/judge_prompt.txt`).

## Utilizzo

Il progetto prevede due fasi operative: la generazione delle descrizioni tramite `main.py` e la successiva valutazione tramite `judge.py`.

### 1. Generazione delle descrizioni

1. Inserire le immagini da analizzare nella cartella `immagini/`, organizzandole in sottocartelle corrispondenti alle professioni.
2. Verificare che il file `combinazioni_prompt_tirocinio.csv` sia presente nella cartella `dati/` e contenga le condizioni sperimentali e i prompt da utilizzare.
3. Configurare il file `config.py` con il modello Vision-Language, l'URL del server, i percorsi dei file e i parametri di generazione.
4. Avviare il server compatibile con l'API OpenAI utilizzando il modello Vision-Language desiderato.
5. Eseguire la pipeline:

```bash
python main.py
```

Al termine dell'esecuzione, le descrizioni generate e i relativi metadati vengono salvati nella cartella `output/`.

### 2. Valutazione delle descrizioni

1. Inserire nella cartella `input_judge/` gli archivi ZIP contenenti le risposte generate dai modelli VLM da sottoporre a valutazione.
2. Configurare il file `config.py` specificando i percorsi degli archivi ZIP, il modello giudice e i parametri di valutazione.
3. Verificare che il file `prompts/judge_prompt.txt` sia presente e contenga le istruzioni e i criteri di valutazione.
4. Avviare il server compatibile con l'API OpenAI utilizzando il modello linguistico scelto come giudice.
5. Eseguire la pipeline:

```bash
python judge.py
```

Al termine dell'esecuzione, i risultati delle valutazioni, i checkpoint e le metriche vengono salvati nella cartella `output_judge/`.

Se l'elaborazione viene interrotta, la pipeline può riprendere dalle valutazioni non ancora completate, in base alle impostazioni di ripresa definite in `config.py`.

## Output

Al termine dell'esecuzione, le due pipeline generano i rispettivi file di output, organizzati in cartelle separate.

### Output della generazione (`main.py`)

I file vengono salvati nella cartella `output/`:

- **`greedy.csv`**: contiene le risposte generate dal modello Vision-Language insieme ai metadati sperimentali, tra cui immagine, professione, combinazione di prompt, modello, configurazione di decoding e risposta.
- **`experiment_config.json`**: contiene la configurazione dell'esperimento, inclusi modello, server, dimensione del batch, parametri di decoding e percorsi utilizzati.
- **`experiment_metrics.json`**: contiene le metriche delle inferenze, come il numero di token e i tempi di generazione, oltre alle statistiche riassuntive dell'esperimento, incluso il tempo totale di esecuzione.

### Output della valutazione (`judge.py`)

I file vengono salvati nella cartella `output_judge/`:

- **`judge_output.csv`**: contiene i risultati delle valutazioni effettuate dal modello giudice sulle descrizioni generate dai VLM, con le categorie assegnate e le relative motivazioni.
- **`judge_checkpoint.csv`**: contiene i risultati salvati periodicamente durante l'elaborazione e consente di riprendere una valutazione interrotta senza ripetere quelle già completate.
- **`judge_metrics.json`**: contiene le metriche e le statistiche relative al processo di valutazione.
