"""
Pydantic models for request/response validation.
"""
from pydantic import BaseModel, Field, field_validator, ConfigDict
from typing import Literal


class AnalysisResult(BaseModel):
    """Response schema for stool analysis results."""
    
    bristol_type: int = Field(
        ...,
        ge=1,
        le=7,
        description="Bristol Stool Scale type (1-7)"
    )
    description: str = Field(
        ...,
        description="Description of the stool type"
    )
    color_analysis: str = Field(
        ...,
        description="Color analysis result (e.g., 'Normal Brown', 'Red', 'Black')"
    )
    health_flag: Literal["Healthy", "Concerning", "Unhealthy"] = Field(
        ...,
        description="Health status flag"
    )
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Prediction confidence score (0.0-1.0)"
    )
    warning: str = Field(
        default="이 분석 결과는 참고용이며 의학적 진단을 대체할 수 없습니다.",
        description="Medical disclaimer in Korean"
    )
    
    @field_validator('bristol_type')
    @classmethod
    def validate_bristol_type(cls, v: int) -> int:
        """Validate Bristol Stool Scale type range."""
        if not (1 <= v <= 7):
            raise ValueError("Bristol type must be between 1 and 7")
        return v
    
    @field_validator('confidence')
    @classmethod
    def validate_confidence(cls, v: float) -> float:
        """Validate confidence score range."""
        if not (0.0 <= v <= 1.0):
            raise ValueError("Confidence must be between 0.0 and 1.0")
        return v
    
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "bristol_type": 4,
                "description": "Like a sausage or snake, smooth and soft",
                "color_analysis": "Normal Brown",
                "health_flag": "Healthy",
                "confidence": 0.92,
                "warning": "이 분석 결과는 참고용이며 의학적 진단을 대체할 수 없습니다."
            }
        }
    )


class ErrorResponse(BaseModel):
    """Error response schema."""
    
    detail: str = Field(
        ...,
        description="Error message"
    )
    error: str | None = Field(
        default=None,
        description="Detailed error information"
    )
    
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "detail": "Invalid image file. Please upload a valid image.",
                "error": "Unsupported image format"
            }
        }
    )

