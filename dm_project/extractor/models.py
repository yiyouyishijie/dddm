from typing import List, Literal
from pydantic import BaseModel, Field


class ReviewModel(BaseModel):
	product_name: str = Field(description="被评论的产品名称")
	sentiment: Literal["positive", "neutral", "negative"] = Field(description="评论的情感倾向")
	summary: str = Field(description="对评论内容的简短总结")
	mentioned_features: List[str] = Field(description="评论中明确提到的产品功能点")
