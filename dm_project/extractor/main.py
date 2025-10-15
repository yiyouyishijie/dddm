from rich import print

from .models import ReviewModel
from .extract import extract_structured_data


def sample_text() -> str:
	return (
		"我最近买了这款XPhone Pro，电池续航很棒，用一天还剩30%。"
		"屏幕色彩鲜艳，但在强光下可读性一般。总体来说体验很不错，"
		"就是希望相机夜景能再提升。"
	)


def main():
	text = sample_text()
	result = extract_structured_data(text, ReviewModel)
	print("[bold green]Validated Object:[/]")
	print(result.model_dump())


if __name__ == "__main__":
	main()
