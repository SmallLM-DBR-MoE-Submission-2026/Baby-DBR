from typing import List, Tuple

from pandas import DataFrame

from .dataset_base import DatasetBase

class DSGutenberg(DatasetBase):

    def _process(self, data: DataFrame) -> Tuple[List[str], List[str]]:
        docs = data[0].tolist()

        cleaned_docs = []

        for doc in docs:
            doc = doc.strip()

            doc = self.default_clean_and_remove_empty([doc])[0]

            if doc.startswith("*") and doc.endswith("*"):
                continue

            if doc.startswith("[") and doc.endswith("]"):
                continue

            if doc.startswith("CHAPTER "):
                continue

            if doc.startswith("= = ="):
                continue

            if doc.startswith("p. "):
                continue

            if doc.startswith("Produced by "):
                continue

            if doc.startswith("HURST & COMPANY"):
                continue

            if doc.startswith("HURST AND COMPANY"):
                continue

            if doc.startswith("NEW YORK HURST & COMPANY"):
                continue

            if len(doc.split(" ")) <= 3:
                continue

            if doc in [
                "By FLORENCE E. SCOTT",
                "A Volume of Cheerfulness in Rhyme and Picture",
                "Pictures by Arthur O. Scott with a Foreword by Lucy Wheelock",
                "The book contains a rhyme for every letter of the alphabet, each illustrated by a full page picture in colors. The verses appeal to the child's sense of humor without being foolish or sensational, and will be welcomed by kindergartners for teaching rhythm in a most entertaining manner."
                "Beautifully printed and bound. In attractive box. Price, Postpaid One Dollar.",
            ]:
                continue

            if len(doc.strip()) > 0:
                cleaned_docs.append(doc)

        return [], cleaned_docs

    def name(self) -> str:
        return "babylm_gutenberg"

    def file_type(self) -> str:
        return "txt"

    def fetch_and_store(self):
        # Fetch + Store
        if not self.exists():
            dataset_content = self.fetch_url("https://huggingface.co/datasets/BabyLM-community/BabyLM-2026-Strict-Small/resolve/main/gutenberg.train.txt")
            if not dataset_content:
                raise FileNotFoundError()
            with open(self.ds_path(), "w+", encoding="utf-8") as f:
                f.write(dataset_content.decode("utf-8"))
        # Check
        with open(self.ds_path(), "r", encoding="utf-8") as f:
            dataset = f.read()
        if not dataset:
            raise FileNotFoundError(f"Dataset {self.name()} not found")

