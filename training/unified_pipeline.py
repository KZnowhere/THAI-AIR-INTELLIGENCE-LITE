"""One run, with identical training stages for Colab and GitHub Actions."""

from training.unified_classification import ClassificationStages
from training.unified_config import ConfigStages
from training.unified_data import DataStages
from training.unified_regression import RegressionStages
from training.unified_release import ReleaseStages
from training.unified_report import ReportStages
from training.unified_selection import SelectionStages
from training.unified_verify import verify_unified_zip


class UnifiedPipeline(
    ConfigStages,
    DataStages,
    RegressionStages,
    ClassificationStages,
    SelectionStages,
    ReportStages,
    ReleaseStages,
):
    def run(self, settings=None):
        self.load_data()
        self.prepare_split()
        self.configure(settings)
        self.train_regression()
        self.prepare_classification()
        self.tune_classification()
        self.validate_classification()
        self.fit_classification()
        self.evaluate()
        self.select()
        self.report()
        verify_unified_zip(self.root, self.FRESH_RF_RUN_ID)
        self.readiness()
        self.release()
        return self
