"""Central configuration, thresholds, country metadata, and skill aliases."""

from dataclasses import dataclass


@dataclass(frozen=True)
class CountryConfig:
    name: str
    currency: str
    annual_min: float
    annual_max: float
    hours_per_year: int = 2080


# Minimum cleaned relevant postings before triggering search broadening.
# Chosen to match the High-confidence threshold (30 postings) so briefs start
# with a statistically meaningful sample when the market supports it.
MIN_RELEVANT_POSTINGS: int = 30

MAX_CLARIFY_ATTEMPTS: int = 2
MAX_BROADEN_ATTEMPTS: int = 2

DEFAULT_MAX_DAYS_OLD: int = 30
BROADEN_MAX_DAYS_OLD: int = 90
DEFAULT_TARGET_POSTINGS: int = 250
MAX_TARGET_POSTINGS: int = 250
ADZUNA_MAX_RESULTS_PER_PAGE: int = 50

SEND_BATCH_SIZE: int = 25
MAX_SEND_CONCURRENCY: int = 3

# Confidence thresholds assigned deterministically in Python.
# High: >= 30 supporting postings with a consistent signal.
# Medium: 10..29 supporting postings (or >= 30 with a mixed signal).
# Low: < 10 supporting postings.
CONFIDENCE_HIGH_MIN: int = 30
CONFIDENCE_MEDIUM_MIN: int = 10
MIN_DISCLOSED_PAY_FOR_DIRECTIONAL: int = 5  # < 5: no median/band; 5..9: directional Low confidence
MIN_SKILL_RECOMMENDATION_COUNT: int = 3  # Recommend a skill only if cited in >= 3 postings
SKILLS_TRUNCATED_CONFIDENCE_CAP: str = "Medium"  # 500-char snippet cap prevents High skill confidence

# Heuristic thresholds for the demand-side Hiring Outlook (0-3 score; not validated benchmarks).
OUTLOOK_MIN_RELEVANT_POSTINGS: int = 10  # Below this, return Competitive with thin-evidence caveat
OUTLOOK_HIGH_VOLUME: int = 200  # Applied to total matching ads reported by Adzuna (or fetched fallback)
OUTLOOK_HIGH_EMPLOYER_CONCENTRATION: float = 0.45  # Top-3 employer share ceiling for dispersed competition
OUTLOOK_RECENCY_MULTIPLIER: float = 1.5  # 7d share must exceed 1.5x an even spread over max_days_old
OUTLOOK_HARD_TO_FILL_SCORE: int = 3
OUTLOOK_COMPETITIVE_MIN_SCORE: int = 1

# Adzuna API supported countries (ISO 3166-1 alpha-2 lowercase).
SUPPORTED_COUNTRIES: dict[str, CountryConfig] = {
    "us": CountryConfig("United States", "USD", 18_000, 800_000),
    "gb": CountryConfig("United Kingdom", "GBP", 14_000, 600_000),
    "in": CountryConfig("India", "INR", 120_000, 30_000_000),
    "ca": CountryConfig("Canada", "CAD", 20_000, 800_000),
    "au": CountryConfig("Australia", "AUD", 25_000, 900_000),
    "de": CountryConfig("Germany", "EUR", 18_000, 600_000),
    "fr": CountryConfig("France", "EUR", 18_000, 600_000),
    "nl": CountryConfig("Netherlands", "EUR", 18_000, 600_000),
    "at": CountryConfig("Austria", "EUR", 18_000, 600_000),
    "be": CountryConfig("Belgium", "EUR", 18_000, 600_000),
    "es": CountryConfig("Spain", "EUR", 12_000, 500_000),
    "it": CountryConfig("Italy", "EUR", 12_000, 500_000),
    "ch": CountryConfig("Switzerland", "CHF", 30_000, 900_000),
    "nz": CountryConfig("New Zealand", "NZD", 25_000, 700_000),
    "sg": CountryConfig("Singapore", "SGD", 18_000, 800_000),
    "pl": CountryConfig("Poland", "PLN", 30_000, 1_200_000),
    "br": CountryConfig("Brazil", "BRL", 18_000, 1_000_000),
    "za": CountryConfig("South Africa", "ZAR", 60_000, 5_000_000),
}

# Static reference FX rates per 1 USD (used only when user requests conversion).
FX_AS_OF: str = "2026-12-14 (configured static reference)"
FX_PER_USD: dict[str, float] = {
    "USD": 1.0,
    "GBP": 0.79,
    "EUR": 0.92,
    "INR": 84.5,
    "CAD": 1.40,
    "AUD": 1.55,
    "NZD": 1.70,
    "CHF": 0.88,
    "SGD": 1.34,
    "PLN": 4.05,
    "BRL": 6.00,
    "ZAR": 18.0,
}

# Canonical skill -> accepted variants (lowercase comparisons after punctuation normalization).
SKILL_ALIASES: dict[str, list[str]] = {
    "Python": ["python", "py"],
    "SQL": ["sql", "t-sql", "tsql", "pl/sql", "plsql"],
    "PostgreSQL": ["postgresql", "postgres", "psql"],
    "MySQL": ["mysql"],
    "MongoDB": ["mongodb", "mongo"],
    "Snowflake": ["snowflake"],
    "BigQuery": ["bigquery", "google bigquery"],
    "Redshift": ["redshift", "amazon redshift"],
    "Power BI": ["power bi", "powerbi"],
    "Tableau": ["tableau"],
    "Looker": ["looker", "looker studio"],
    "Excel": ["excel", "ms excel", "microsoft excel"],
    "R": ["r programming", "r language", "rstudio"],
    "Pandas": ["pandas"],
    "NumPy": ["numpy"],
    "Scikit-learn": ["scikit-learn", "sklearn", "scikit learn"],
    "PyTorch": ["pytorch"],
    "TensorFlow": ["tensorflow"],
    "Spark": ["spark", "apache spark", "pyspark"],
    "Airflow": ["airflow", "apache airflow"],
    "dbt": ["dbt", "data build tool"],
    "Kafka": ["kafka", "apache kafka"],
    "JavaScript": ["javascript", "js", "ecmascript"],
    "TypeScript": ["typescript", "ts"],
    "React": ["react", "reactjs", "react.js"],
    "Node.js": ["node.js", "nodejs", "node"],
    "Next.js": ["next.js", "nextjs"],
    "Java": ["java"],
    "Go": ["golang", "go language"],
    "C++": ["c++", "cpp", "c/c++", "c / c++"],
    "C#": ["c#", "csharp", "c sharp"],
    "AWS": ["aws", "amazon web services"],
    "Azure": ["azure", "microsoft azure"],
    "GCP": ["gcp", "google cloud", "google cloud platform"],
    "Docker": ["docker"],
    "Kubernetes": ["kubernetes", "k8s"],
    "Terraform": ["terraform"],
    "Git": ["git", "github", "gitlab"],
    "CI/CD": ["ci/cd", "cicd", "github actions", "jenkins"],
    "REST API": ["rest api", "restful", "rest apis"],
    "GraphQL": ["graphql"],
    "LangChain": ["langchain"],
    "LangGraph": ["langgraph"],
    "LLM": ["llm", "llms", "large language model", "large language models"],
    "ETL": ["etl", "elt", "data pipeline", "data pipelines"],
    "Statistics": ["statistics", "statistical analysis", "a/b testing", "ab testing"],
    "Machine Learning": ["machine learning", "ml"],
}

# Job titles / role labels that models occasionally emit as skills and must be dropped.
NON_SKILL_TITLES: set[str] = {
    "sdet",
    "software engineer",
    "software developer",
    "data analyst",
    "data scientist",
    "data engineer",
    "business analyst",
    "product manager",
    "project manager",
    "qa engineer",
    "devops engineer",
    "architect",
    "manager",
    "director",
    "lead",
    "intern",
}
