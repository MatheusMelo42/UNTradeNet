# Context and Role
Act as a Senior AI/NLP Engineer. We are building a Python-based NLP pipeline to analyze UN Speeches. The goal is to compute a geopolitical "Alignment Score" between pairs of speeches based on *what* they talk about and *how* they feel about those entities/topics. 

Standard document-level cosine similarity on large texts fails due to vector dilution. You must implement a multi-stage pipeline that breaks speeches into semantic chunks, extracts entities/topics, performs Aspect-Based Sentiment Analysis (ABSA) via an LLM, and calculates alignment based on Speech-Level Stance Vectors.

# Tech Stack Expectations
*   **Language:** Python 3.10+
*   **Chunking / Embeddings:** `sentence-transformers` (e.g., `all-MiniLM-L6-v2`) or `langchain` / `llama-index` semantic splitters.
*   **NER:** `GLiNER` or `spaCy` (large web model).
*   **Topic Modeling:** `bertopic`
*   **LLM Integration (ABSA):** `instructor` or `pydantic` with `openai` (for structured JSON outputs using `gpt-4o-mini` or a local equivalent).
*   **Data Processing & Math:** `pandas`, `numpy`, `scikit-learn`, `itertools`.

# Pipeline Requirements

Please implement this system modularly. Create separate classes/modules for each of the following phases:

## Phase 1: Data Ingestion & Semantic Chunking
**Input:** Raw text of UN speeches + Metadata (`speech_id`, `country`, `year`).
**Task:**
1. Split each document into sentences.
2. Embed each sentence using a fast SentenceTransformer model.
3. Calculate the cosine similarity between adjacent sentences.
4. Identify chunk boundaries by detecting local minima in the similarity scores (using a percentile threshold or standard deviation dropout).
**Output:** A list of `Chunk` objects containing: `chunk_id`, `speech_id`, `country`, `year`, and text content.

## Phase 2: Entity & Topic Extraction
**Input:** List of semantic chunks.
**Task:**
1. **NER:** Run the chunks through GLiNER or spaCy to extract geopolitical entities (Countries, Organizations, Regions, Treaties). Filter out irrelevant generic entities.
2. **Topic Modeling:** Fit BERTopic on the corpus of chunks to assign a primary topic to each chunk.
**Output:** Chunks enriched with a list of `entities_mentioned` and a `topic_id`.

## Phase 3: Aspect-Based Sentiment Analysis (ABSA) via LLM
**Input:** Chunks that contain at least one extracted entity.
**Task:**
Pass the chunk text and its extracted entities to an LLM to determine the specific stance the speaker has towards *each* entity. 
*Constraint:* You MUST enforce structured output using Pydantic. Use the following schema logic:
```python
class EntityStance(BaseModel):
    entity: str
    sentiment_score: float = Field(..., ge=-1.0, le=1.0, description="Sentiment from -1.0 (highly negative) to 1.0 (highly positive). 0.0 is neutral.")
    reasoning: str

class ChunkAnalysis(BaseModel):
    stances: List[EntityStance]
```
**Output:** A structured dataset mapping `(speech_id, country, year, entity) -> List of sentiment_scores`.

## Phase 4: Speech-Level Dyadic Alignment Calculation
**Input:** The structured stance dataset.
**Task:**
1. **Aggregate Sentiments per Speech:** For each individual speech (`speech_id`), aggregate the sentiment scores for each entity/topic mentioned within that specific speech (e.g., average sentiment of Speech X towards "NATO").
2. **Construct Speech-Level Stance Vectors:** Construct a vector for every `speech_id` where Columns are Entities/Topics and Values are the aggregate sentiment scores for that speech.
3. **Calculate Dyadic Metrics:** For *every unique pair of speeches (speech dyad)* (typically paired within the same session/year or across time), calculate:
    *   **Cosine Similarity** (Alignment Score) between Speech A's vector and Speech B's vector.
    *   **Shared Entity Count** (Number of overlapping entities mentioned in both speeches).
    *   **Euclidean Distance** between their shared stance dimensions.
**Output:** A dyadic DataFrame at the speech level with the following columns: 
`[Year, Speech_ID_A, Speech_ID_B, Country_A, Country_B, Alignment_Score, Shared_Entities_Count, Euclidean_Distance]`

# Coding Standards & Deliverables
1. Write clean, production-ready code with Type Hints and Docstrings.
2. Implement robust error handling (especially for the LLM API calls).
3. Use a `main.py` entry point that ties the modules together with mock data (e.g., sample speeches from different countries) so I can test the flow immediately.
4. Add `logging` to track the progress of chunking and API calls.

Please begin by generating the directory structure and the main `Pipeline` orchestrator, then implement the phases step-by-step.