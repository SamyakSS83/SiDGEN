import json
import pandas as pd
from pathlib import Path
from typing import Dict, List, Any
import logging

logger = logging.getLogger(__name__)

class ReportGenerator:
    """Generates evaluation reports in JSON and CSV/Excel formats."""
    
    def __init__(self, output_dir: Path):
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def save_metrics(self, metrics: Dict[str, Any], prefix: str = ""):
        filename = f"{prefix}metrics.json" if prefix else "metrics.json"
        with open(self.output_dir / filename, "w") as f:
            json.dump(metrics, f, indent=4)
        logger.info(f"Saved metrics to {self.output_dir / filename}")

    def save_generated_samples(self, samples_df: pd.DataFrame, prefix: str = ""):
        filename = f"{prefix}generated_samples.csv" if prefix else "generated_samples.csv"
        samples_df.to_csv(self.output_dir / filename, index=False)
        logger.info(f"Saved samples to {self.output_dir / filename}")

    def generate_summary_report(self, all_results: List[Dict[str, Any]]):
        """Generates a high-level summary of all evaluations."""
        summary_df = pd.DataFrame(all_results)
        summary_df.to_csv(self.output_dir / "summary_report.csv", index=False)
        logger.info(f"Generated summary report at {self.output_dir / 'summary_report.csv'}")
