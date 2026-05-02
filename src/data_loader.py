"""Data loader for DOU articles JSONL files."""
import json
from pathlib import Path
from typing import List, Dict, Any
from dataclasses import dataclass

from normalization import _normalize_input


@dataclass
class Article:
    """Represents a single DOU article."""
    url: str
    text: str
    title: str
    author: str
    stats: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        """Convert article to dictionary."""
        return {
            "url": self.url,
            "text": self.text,
            "title": self.title,
            "author": self.author,
            "stats": self.stats
        }

def clear_text(text: str):
    return _normalize_input(text)



def load_articles(jsonl_path: str) -> List[Article]:
    """
    Load articles from JSONL file.

    Args:
        jsonl_path: Path to the JSONL file containing articles

    Returns:
        List of Article objects

    Raises:
        FileNotFoundError: If the file doesn't exist
        json.JSONDecodeError: If JSON parsing fails
    """
    path = Path(jsonl_path)
    if not path.exists():
        raise FileNotFoundError(f"Article file not found: {jsonl_path}")

    articles = []
    with open(path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue

            try:
                data = json.loads(line)
                article = Article(
                    url=data.get("url", ""),
                    text=clear_text(data.get("text", "")),
                    title=clear_text(data.get("title", "")),
                    author=data.get("author", {}).get("name", "") if isinstance(data.get("author"), dict) else "",
                    stats=data.get("stats", {})
                )
                articles.append(article)
            except json.JSONDecodeError as e:
                print(f"Warning: Failed to parse line {line_num}: {e}")
                continue
    # articles = articles[:10]
    print(f"Loaded {len(articles)} articles from {jsonl_path}")
    return articles


def load_question(jsonl_path: str, question_id: str) -> Dict[str, Any]:
    """
    Load a specific question from JSONL file.

    Args:
        jsonl_path: Path to the JSONL file
        question_id: The ID of the question to load

    Returns:
        Question dictionary with 'question', 'subquestions', and optional 'lang'
    """
    path = Path(jsonl_path)
    if not path.exists():
        raise FileNotFoundError(f"Question file not found: {jsonl_path}")

    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            try:
                data = json.loads(line)
                if data.get("question_id") == question_id:
                    return data
            except json.JSONDecodeError:
                continue

    raise ValueError(f"Question {question_id} not found in {jsonl_path}")


def load_all_questions(jsonl_path: str) -> List[Dict[str, Any]]:
    """
    Load all questions from JSONL file.

    Args:
        jsonl_path: Path to the JSONL file

    Returns:
        List of question dictionaries
    """
    path = Path(jsonl_path)
    if not path.exists():
        raise FileNotFoundError(f"Question file not found: {jsonl_path}")

    questions = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            try:
                questions.append(json.loads(line))
            except json.JSONDecodeError as e:
                print(f"Warning: Failed to parse line: {e}")
                continue

    print(f"Loaded {len(questions)} questions from {jsonl_path}")
    return questions