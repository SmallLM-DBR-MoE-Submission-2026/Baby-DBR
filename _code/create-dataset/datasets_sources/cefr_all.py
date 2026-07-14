from .cefr_base import CefrBaseDataset

class DSCefrSPDataset(CefrBaseDataset):
    def name(self) -> str:
        return "cefr_sp_en"

    def fetch_and_store(self):
        self.fetch_and_store_hf_dataset("UniversalCEFR/cefr_sp_en", "train")

class DSCefrReadmeDataset(CefrBaseDataset):
    def name(self) -> str:
        return "cefr_readme_en"

    def fetch_and_store(self):
        self.fetch_and_store_hf_dataset("UniversalCEFR/readme_en", "train")

class DSCefrAsagDataset(CefrBaseDataset):
    def name(self) -> str:
        return "cefr_asag_en"

    def fetch_and_store(self):
        self.fetch_and_store_hf_dataset("UniversalCEFR/cefr_asag_en", "train")

class DSCefrIcle500Dataset(CefrBaseDataset):
    def clean_cefr_doc(self, doc: str) -> str:
        return doc.replace("Title: ", "")

    def name(self) -> str:
        return "cefr_icle500_en"

    def fetch_and_store(self):
        self.fetch_and_store_hf_dataset("UniversalCEFR/icle500_en", "train")

class DSCefrElgDataset(CefrBaseDataset):
    def name(self) -> str:
        return "cefr_elg_en"

    def fetch_and_store(self):
        self.fetch_and_store_hf_dataset("UniversalCEFR/elg_cefr_en", "train")

class DSCefrCambridgeExamsDataset(CefrBaseDataset):
    def clean_cefr_doc(self, doc: str) -> str:
        first_empty_line = doc.find("\n\n")
        if first_empty_line != -1:
            title = doc[:first_empty_line].strip()
            if len(title.split()) <= 10:
                doc_without_title = doc[first_empty_line:].lstrip()
                return doc_without_title
                
        return doc

    def name(self) -> str:
        return "cefr_cambridge_exams_en"

    def fetch_and_store(self):
        self.fetch_and_store_hf_dataset("UniversalCEFR/cambridge_exams_en", "train")