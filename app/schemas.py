from pydantic import BaseModel, ConfigDict, Field

from app.config import FEATURE_COLUMNS


# Pydantic validates the exact dataset schema. Extra fields are rejected.
class TransactionFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid")

    Time: float = Field(ge=0)
    V1: float
    V2: float
    V3: float
    V4: float
    V5: float
    V6: float
    V7: float
    V8: float
    V9: float
    V10: float
    V11: float
    V12: float
    V13: float
    V14: float
    V15: float
    V16: float
    V17: float
    V18: float
    V19: float
    V20: float
    V21: float
    V22: float
    V23: float
    V24: float
    V25: float
    V26: float
    V27: float
    V28: float
    Amount: float = Field(ge=0)

    def to_feature_dict(self) -> dict:
        data = self.model_dump()
        return {column: data[column] for column in FEATURE_COLUMNS}
