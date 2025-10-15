from rich import print

from .agent import run_triage


def sample_issue() -> dict:
	return {
		"title": "App crashes when clicking save",
		"body": (
			"Steps to reproduce: open settings, change an option, click save. "
			"Observed: application throws an exception and crashes. Expected: settings are saved."
		),
	}


def main():
	issue = sample_issue()
	result = run_triage(issue)
	print("[bold green]Triage Result:[/]")
	print(result)


if __name__ == "__main__":
	main()
