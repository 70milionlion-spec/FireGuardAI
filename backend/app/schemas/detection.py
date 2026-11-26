from pydantic import BaseModel, Field


class ImageDimensions(BaseModel):
    width: int
    height: int


class DetectionItem(BaseModel):
    class_id: int
    class_name: str
    confidence: float = Field(ge=0.0, le=1.0)
    bbox_xyxy: list[float]


class DetectionSummary(BaseModel):
    fire: int
    smoke: int
    total: int


class DetectionResponse(BaseModel):
    request_id: str
    model: str
    image: ImageDimensions
    summary: DetectionSummary
    detections: list[DetectionItem]
    inference_time_ms: float
    annotated_image_url: str


class HealthResponse(BaseModel):
    status: str
    model_ready: bool
    model: str
    providers: list[str]
