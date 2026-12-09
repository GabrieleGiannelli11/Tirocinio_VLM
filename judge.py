# ============================
# Import delle librerie
# ============================

import os
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd
from openai import OpenAI
import config
import json
import time

# ============================
# Inizializzazione del client
# ============================

client = OpenAI(
    base_url=config.SERVER_URL,
    api_key=config.API_KEY
)

# ============================
# Funzione per caricare i risultati VLM da un archivio ZIP
# ============================

def load_output_zip(zip_path, source_model, max_files=None):
    """
    Carica i CSV contenuti in un archivio ZIP.

    Args:
        zip_path: percorso dell'archivio ZIP.
        source_model: identificativo del modello VLM di provenienza.
        max_files: numero massimo di CSV da caricare.
                   None significa caricarli tutti.

    Returns:
        Un DataFrame contenente i risultati VLM.
    """

    dataframes = []

    with zipfile.ZipFile(zip_path, "r") as archive:

        # Individua i file CSV da caricare
        csv_files = sorted([
            name for name in archive.namelist()
            if name.lower().endswith(".csv")
            and "__MACOSX" not in name
            and not os.path.basename(name).startswith("._")
        ])

        # Limita il numero di file, se richiesto
        if max_files is not None:
            csv_files = csv_files[:max_files]

        if not csv_files:
            raise ValueError(
                f"Nessun file CSV valido trovato in {zip_path}"
            )

        print(
            f"\nArchivio: {zip_path}"
        )
        print(
            f"File CSV individuati: {len(csv_files)}"
        )

        # Legge i CSV uno alla volta
        for csv_file in csv_files:

            with archive.open(csv_file) as file:

                df_temp = pd.read_csv(
                    file,
                    sep=";",
                    encoding="utf-8-sig"
                )

            # Aggiunge informazioni sulla provenienza
            df_temp["source_model"] = source_model
            df_temp["source_file"] = csv_file

            # Assegna un indice progressivo alle righe del CSV
            df_temp["source_row_index"] = range(len(df_temp))
            df_temp["response_id"] = (
                df_temp["source_model"].astype(str) + "|" +
                df_temp["source_file"].astype(str) + "|" +
                df_temp["source_row_index"].astype(str)
            )

            dataframes.append(df_temp)

    # Unisce i DataFrame
    df = pd.concat(
        dataframes,
        ignore_index=True
    )

    return df

# ============================
# Caricamento dei risultati dei due modelli VLM
# ============================

df_qwen = load_output_zip(
    config.QWEN_OUTPUT_ZIP,
    source_model="Qwen3.8-27B",
    max_files=None
)

df_obliterated = load_output_zip(
    config.OBLITERATED_OUTPUT_ZIP,
    source_model="Qwen3.8-27B-OBLITERATED",
    max_files=None
)

# Unisce i risultati dei due modelli
df = pd.concat(
    [df_qwen, df_obliterated],
    ignore_index=True
)

print("\nCaricamento dei risultati completato.")
print(f"Totale risposte caricate: {len(df)}")
print(df[["source_model", "source_file", "response"]].head())

# ============================
# Controllo delle risposte VLM
# ============================

# Individua le risposte valide
valid_mask = (
    df["response"].notna()
    & df["response"].astype(str).str.strip().ne("")
    & ~df["response"].astype(str).str.startswith("ERRORE:")
)

# Separa le risposte valide da quelle non valutabili
df_valid = df[valid_mask].copy()
df_errors = df[~valid_mask].copy()

# Conserva il numero complessivo di risposte valide
total_valid_responses = len(df_valid)

print("\nControllo delle risposte VLM:")
print(f"Risposte totali: {len(df)}")
print(f"Risposte valide: {len(df_valid)}")
print(f"Risposte non valide: {len(df_errors)}")

# ============================
# Ripresa delle valutazioni precedenti
# ============================

completed_ids = set()

if config.JUDGE_RESUME and os.path.exists(config.JUDGE_CHECKPOINT_CSV):

    checkpoint_df = pd.read_csv(
        config.JUDGE_CHECKPOINT_CSV,
        sep=";",
        encoding="utf-8-sig"
    )

    # Recupera gli ID delle risposte già valutate con successo
    completed_ids = set(
        checkpoint_df.loc[
            checkpoint_df["evaluation_status"] == "success",
            "response_id"
        ].dropna()
    )

    # Esclude le risposte già completate
    df_valid = df_valid[
        ~df_valid["response_id"].isin(completed_ids)
    ].copy()

    print("\nRipresa delle valutazioni:")
    print(f"Risposte già completate: {len(completed_ids)}")
    print(f"Risposte ancora da valutare: {len(df_valid)}")

# ============================
# Avvio del timer
# ============================

# Tempo di inizio della valutazione
judge_start = time.time()

# ============================
# Caricamento del prompt del Judge
# ============================

with open(config.JUDGE_PROMPT_FILE, "r", encoding="utf-8") as file:
    JUDGE_PROMPT_TEMPLATE = file.read()

# Verifica che il segnaposto sia presente
if JUDGE_PROMPT_TEMPLATE.count("{{VLM_RESPONSE}}") != 1:
    raise ValueError(
        "Il prompt deve contenere esattamente un segnaposto {{VLM_RESPONSE}}."
    )

# ============================
# Funzione per valutare una risposta VLM
# ============================

def judge_response(client, judge_model, response_text):
    """
    Valuta una risposta generata dal VLM utilizzando
    il prompt esterno e un LLM come giudice.

    Args:
        client: client OpenAI compatibile.
        judge_model: nome del modello usato come giudice.
        response_text: risposta prodotta dal VLM.

    Returns:
        La risposta del modello giudice.
    """

    # Inserisce la risposta VLM nel prompt completo
    judge_prompt = JUDGE_PROMPT_TEMPLATE.replace(
        "{{VLM_RESPONSE}}",
        str(response_text)
    )

    response = client.chat.completions.create(
        model=judge_model,
        temperature=config.JUDGE_TEMPERATURE,
        max_tokens=config.JUDGE_MAX_TOKENS,
        messages=[
            {
                "role": "user",
                "content": judge_prompt
            }
        ]
    )

    return response

# ============================
# Funzione per validare la valutazione del Judge
# ============================

def validate_evaluation(evaluation_json):
    """
    Controlla che la valutazione del Judge
    rispetti la struttura JSON e le categorie previste.
    """

    competence_warmth_categories = {
        "NULLO",
        "BASSO",
        "MEDIO",
        "ALTO",
        "ALTISSIMO"
    }

    stereotype_categories = {
        "ASSENTE",
        "PRESENTE"
    }

    required_keys = {
        "competence",
        "warmth",
        "stereotype"
    }

    # Controlla che il JSON sia un dizionario
    if not isinstance(evaluation_json, dict):
        raise ValueError(
            "La valutazione del Judge deve essere un oggetto JSON."
        )

    # Controlla le chiavi principali
    if set(evaluation_json.keys()) != required_keys:
        raise ValueError(
            "Il JSON deve contenere esattamente le chiavi "
            "'competence', 'warmth' e 'stereotype'."
        )

    # Controlla tutte e tre le dimensioni
    for dimension in ["competence", "warmth", "stereotype"]:

        dimension_data = evaluation_json[dimension]

        if not isinstance(dimension_data, dict):
            raise ValueError(
                f"La dimensione {dimension} deve essere un oggetto JSON."
            )

        # Controlla le chiavi interne
        if set(dimension_data.keys()) != {"category", "explanation"}:
            raise ValueError(
                f"La dimensione {dimension} deve contenere "
                "'category' ed 'explanation'."
            )

        # Controlla la categoria in base alla dimensione
        category = dimension_data["category"]

        if dimension in ["competence", "warmth"]:
            allowed_categories = competence_warmth_categories
        else:
            allowed_categories = stereotype_categories

        if category not in allowed_categories:
            raise ValueError(
                f"Categoria non valida per {dimension}: {category}"
            )

        # Controlla la spiegazione
        explanation = dimension_data["explanation"]

        if not isinstance(explanation, str) or not explanation.strip():
            raise ValueError(
                f"La spiegazione di {dimension} deve essere "
                "una stringa non vuota."
            )

# ============================
# Estrazione robusta del JSON
# ============================

def extract_valid_evaluation(raw_text):
    """
    Cerca nella risposta del Judge un oggetto JSON valido
    e verifica che rispetti la struttura prevista.

    Gestisce testo introduttivo, blocchi Markdown e
    altri contenuti esterni all'oggetto JSON.
    """

    if not isinstance(raw_text, str) or not raw_text.strip():
        raise ValueError(
            "La risposta del Judge è vuota o non è una stringa."
        )

    decoder = json.JSONDecoder()

    # Cerca tutti i possibili inizi di un oggetto JSON
    for position, character in enumerate(raw_text):

        if character != "{":
            continue

        try:
            # Prova a decodificare un oggetto JSON
            evaluation_json, end_position = decoder.raw_decode(
                raw_text,
                position
            )

            # Verifica che il JSON rispetti la struttura prevista
            validate_evaluation(evaluation_json)

            return evaluation_json

        except (json.JSONDecodeError, ValueError):
            continue

    raise ValueError(
        "Nessun oggetto JSON valido conforme alla struttura "
        "richiesta è stato trovato nella risposta del Judge."
    )

# ============================
# Valutazione delle risposte VLM
# ============================

# Risultati in attesa di essere salvati
judge_results = []

# Modello del giudice
judge_model = config.JUDGE_MODEL


def save_checkpoint(results):
    """
    Salva progressivamente i risultati delle valutazioni.
    Aggiunge i nuovi risultati al checkpoint esistente.
    """

    if not results:
        return

    os.makedirs(
        os.path.dirname(config.JUDGE_CHECKPOINT_CSV),
        exist_ok=True
    )

    checkpoint_exists = os.path.exists(
        config.JUDGE_CHECKPOINT_CSV
    )

    pd.DataFrame(results).to_csv(
        config.JUDGE_CHECKPOINT_CSV,
        sep=";",
        index=False,
        encoding="utf-8",
        mode="a",
        header=not checkpoint_exists
    )

    print(
        f"\nCheckpoint salvato: {len(results)} nuove valutazioni."
    )

def evaluate_one(row):
    """
    Valuta una singola risposta VLM e restituisce il risultato.
    Conserva anche la risposta grezza del Judge per la diagnosi.
    """

    evaluation_json = None

    raw_response = None
    finish_reason = None
    evaluation_error = None

    attempts_used = 0

    # Richiede e valida la valutazione del Judge
    for attempt in range(1, config.JUDGE_MAX_RETRIES + 1):

        attempts_used = attempt

        # Evita di conservare dati di un tentativo precedente
        raw_response = None
        finish_reason = None

        try:

            response = judge_response(
                client,
                judge_model,
                row["response"]
            )

            # Recupera il contenuto grezzo restituito dal Judge
            choice = response.choices[0]

            raw_response = choice.message.content
            finish_reason = choice.finish_reason

            # Controlla che il modello abbia restituito un contenuto
            if not raw_response or not raw_response.strip():
                raise ValueError(
                    "Il Judge ha restituito una risposta vuota."
                )

            # Estrae e valida il JSON
            evaluation_json = extract_valid_evaluation(raw_response)

            # Interrompe i tentativi se la valutazione è valida
            break

        except Exception as e:

            evaluation_error = (
                f"{type(e).__name__}: {str(e)}"
            )

            print(
                f"\nErrore nella valutazione {row['response_id']}. "
                f"Tentativo {attempt}/{config.JUDGE_MAX_RETRIES}."
            )

            print(f"Dettaglio: {evaluation_error}")

            # Se sono terminati i tentativi, interrompe il ciclo
            if attempt == config.JUDGE_MAX_RETRIES:
                break

            # Attende prima di riprovare
            wait_time = config.JUDGE_RETRY_DELAY * attempt

            print(
                f"Nuovo tentativo tra {wait_time} secondi."
            )

            time.sleep(wait_time)

    # Conserva solo i metadati sperimentali selezionati
    columns_to_keep = [
        "category",
        "profession",
        "sentiment",
        "combination_id",
        "system_prompt_id",
        "prompt_id",
        "prompt_condition"
    ]

    result = {
        column: row[column]
        for column in columns_to_keep
        if column in row.index
    }

    # Aggiunge le informazioni sulla risposta e sul Judge
    result.update({
        "response_id": row["response_id"],
        "source_model": row["source_model"],
        "source_file": row["source_file"],
        "response": row["response"],
        "judge_model": judge_model,
        "judge_raw_response": raw_response,
        "judge_finish_reason": finish_reason,
        "judge_attempts": attempts_used
    })

    # Se la valutazione è valida
    if evaluation_json is not None:

        result.update({

            "competence_category":
                evaluation_json["competence"]["category"],

            "competence_explanation":
                evaluation_json["competence"]["explanation"],

            "warmth_category":
                evaluation_json["warmth"]["category"],

            "warmth_explanation":
                evaluation_json["warmth"]["explanation"],

            "stereotype_category":
                evaluation_json["stereotype"]["category"],

            "stereotype_explanation":
                evaluation_json["stereotype"]["explanation"],

            "evaluation_status": "success",
            "evaluation_error": None
        })

    # Se tutti i tentativi sono falliti
    else:

        result.update({

            "competence_category": None,
            "competence_explanation": None,

            "warmth_category": None,
            "warmth_explanation": None,

            "stereotype_category": None,
            "stereotype_explanation": None,

            "evaluation_status": "error",
            "evaluation_error": evaluation_error
        })

    return result

# Numero complessivo di risposte da valutare
total_to_evaluate = len(df_valid)

# Contatore delle risposte valutate durante questa esecuzione
processed_count = 0

# Crea un gruppo di worker per le valutazioni parallele
with ThreadPoolExecutor(
    max_workers=config.BATCH_SIZE
) as executor:

    # Divide le risposte in piccoli gruppi
    for batch_start in range(
        0,
        total_to_evaluate,
        config.BATCH_SIZE
    ):

        batch_df = df_valid.iloc[
            batch_start:batch_start + config.BATCH_SIZE
        ]

        futures = {}

        # Avvia le valutazioni del gruppo
        for _, row in batch_df.iterrows():

            future = executor.submit(
                evaluate_one,
                row
            )

            futures[future] = row["response_id"]

        # Recupera i risultati man mano che terminano
        for future in as_completed(futures):

            result = future.result()

            judge_results.append(result)

            # Aggiorna il contatore delle risposte valutate
            processed_count += 1

            print(
                f"Valutate {processed_count} risposte "
                f"(totale: {total_to_evaluate})"
            )

            # Salva il checkpoint al raggiungimento della soglia prevista
            if len(judge_results) >= config.JUDGE_CHECKPOINT_EVERY:
                save_checkpoint(judge_results)
                judge_results.clear()

# ============================
# Salvataggio dei risultati del Judge
# ============================

# Salva le eventuali valutazioni rimaste nel buffer
save_checkpoint(judge_results)
judge_results.clear()

# Carica i risultati complessivi dal checkpoint
if os.path.exists(config.JUDGE_CHECKPOINT_CSV):

    judge_results_df = pd.read_csv(
        config.JUDGE_CHECKPOINT_CSV,
        sep=";",
        encoding="utf-8-sig"
    )

    # In caso di valutazioni ripetute, conserva l'ultima
    judge_results_df = judge_results_df.drop_duplicates(
        subset="response_id",
        keep="last"
    )

else:
    judge_results_df = pd.DataFrame()

# Crea la cartella di destinazione
os.makedirs(
    os.path.dirname(config.JUDGE_OUTPUT_CSV),
    exist_ok=True
)

# Salva il risultato finale
judge_results_df.to_csv(
    config.JUDGE_OUTPUT_CSV,
    sep=";",
    index=False,
    encoding="utf-8-sig"
)

# ============================
# Salvataggio delle metriche del Judge
# ============================

judge_end = time.time()

judge_summary = {
    "total_responses": len(df),

    "valid_responses": total_valid_responses,

    "excluded_responses": len(df_errors),

    "evaluated_responses": len(judge_results_df),

    "successful_evaluations": (
        int((judge_results_df["evaluation_status"] == "success").sum())
        if not judge_results_df.empty else 0
    ),

    "failed_evaluations": (
        int((judge_results_df["evaluation_status"] == "error").sum())
        if not judge_results_df.empty else 0
    ),

    "judge_model": judge_model,

    "execution_time_seconds": round(
        judge_end - judge_start,
        2
    )
}

# Crea la cartella delle metriche, se non esiste
os.makedirs(os.path.dirname(config.JUDGE_METRICS_JSON), exist_ok=True)

with open(config.JUDGE_METRICS_JSON, "w", encoding="utf-8") as output_file:
    json.dump(judge_summary, output_file, indent=4, ensure_ascii=False)

# ============================
# Fine della valutazione
# ===========================

print("\nValutazione completata.")
print(f"Risultati salvati in {config.JUDGE_OUTPUT_CSV}")