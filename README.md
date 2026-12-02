# HERMES FALC Simplification Assistant

HERMES helps people create French *Facile à lire et à comprendre* (FALC) drafts. Its objective is to make information easier to understand while preserving the source facts. A local language model drafts simpler French using explicit FALC guidance and validated examples. Automated checks surface potential issues, and a person can review or correct the draft.

## Professor-approved architecture

```mermaid
flowchart TD
    subgraph A[ A · Knowledge preparation ]
        Rules[FALC rules] --> KB[Knowledge base]
        Lexicons[Lexicons] --> KB
        Examples[Validated examples] --> KB
        KB --> Index[Vector index]
    end
    subgraph B[ B · Document processing ]
        Upload[Upload or paste] --> Clean[Parse and clean]
        Clean --> Split[Split into sentences]
        Split --> NLP[spaCy analysis]
        NLP --> Flags[Diagnosis flags]
        Flags --> Retrieve[Retrieve help]
        Retrieve --> Generate[LLM generation]
        Generate --> Verify[Verification]
        Verify -->|Failure and bounded retry| Generate
        Verify --> Assemble[Assemble and record changes]
    end
    subgraph C[ C · Human feedback loop ]
        Review[Side-by-side review] --> Correction[Correction record]
        Correction --> Feedback[Feedback database]
        Feedback --> Approved[Approved items]
    end
    KB --> Retrieve
    Index --> Retrieve
    Assemble --> Review
    Approved --> Index
```

## Review a FALC draft

After generation, the original and one editable draft appear side by side. For the municipal decision check, HERMES shows the source and draft phrases together beside the editor. Other potential meaning issues appear above the comparison. Findings refer to the generated draft. Save the draft as-is to accept it, or edit it and select a correction category.

Open **Show how it was simplified** to inspect the technical walkthrough and the full automatic reports.

| Stage | What the integrated app shows |
| --- | --- |
| Input and diagnosis | Cleaned French text, source sentences, spaCy analysis, and the automatic rule findings. |
| Retrieval | The source rule instructions and example pairs passed to generation, including example IDs and similarity scores. If the index is unavailable, the app displays that status and continues with rule guidance. |
| Generation and verification | The first draft, the result of one CPM1 repair attempt when triggered, a diff if the repair changed the draft, and separate FALC and meaning reports. |

### Run locally

From the repository root, use a Python environment with the required packages and run a local Ollama instance. Both default models are used by the integrated app.

```sh
python -m pip install streamlit spacy wordfreq pandas chromadb sentence-transformers
python -m spacy download fr_core_news_md
ollama pull mistral:latest
ollama pull phi3:mini
python -m streamlit run app/streamlit_app_integrated.py
```

The app opens the existing `falc_examples` collection under `chroma_falc_db/`. To build or refresh the collection from `data/falc_fr.csv`, run `python -m rag.rag_retriever`. The script prompts for a manual retrieval test after building the index. The first retrieval may need to download the embedding model.

1. Keep the prefilled example about a municipal decision, or paste a French sentence.
2. Select **Generate FALC draft and evaluate**. For the architecture demo, select **Show how it was simplified** and open the walkthrough sections in order.
3. Compare the source and draft. Check that the draft still says the municipality **decided** to act and preserves the idea of personalized support.
4. Save an acceptance or edit the draft and select a correction category. Review records are stored under `.hermes_reviews/` in the working directory. These files contain the source and reviewed text and are ignored by Git.

Run the focused meaning regressions with `python -m unittest discover -s tests -p test_meaning_regressions.py -v`.

### Check whether the review flow helps

Use a few short public-service notices with clear facts to preserve, such as a deadline, a condition, or who should act. Have a FALC reviewer work on comparable notices with and without HERMES. Record time to an acceptable draft, meaning errors caught or missed, and the edits needed. Ask intended readers to use the reviewed text to answer questions such as what to do and by when.

## Remaining work toward deployment

1. Add document upload and export while preserving paragraph, heading, and list structure.
2. Add a review database and an explicit approval step for reusing corrections in retrieval.
3. Compare the four configurations in the project brief on held-out texts. Measure FALC findings, meaning errors, human correction effort, and approval rates.
4. Package the app, Ollama, the index, and the review store for a private pilot with authentication, HTTPS, backups, and monitoring.

Automated checks cover implemented text rules. Final FALC review involves intended readers and human reviewers.
