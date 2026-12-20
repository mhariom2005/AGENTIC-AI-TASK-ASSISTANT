
    def list_models(self) -> list[str]:
        """List all models visible to this API key, following pagination."""
        models: list[str] = []
        page_token: Optional[str] = None

        try:
            while True:
                params = {"pageSize": 100}
                if page_token:
                    params["pageToken"] = page_token

                response = self.session.get(
                    f"{self.settings.gemini_base_url.rstrip('/')}/models",
                    headers=self._headers(),
                    params=params,
                    timeout=min(15.0, self._timeout()),
                )
                response.raise_for_status()
                data = response.json()

                models.extend(
                    item.get("name", "").removeprefix("models/")
                    for item in data.get("models", [])
                    if item.get("name")
                )

                page_token = data.get("nextPageToken")
                if not page_token:
                    break

            return models

        except requests.exceptions.Timeout as exc:
            raise LLMTimeoutError(
                "Gemini model-list request timed out."
            ) from exc
        except requests.exceptions.HTTPError as exc:
            raise LLMConnectionError(
                f"Gemini rejected the model-list request: {exc}"
            ) from exc
        except requests.exceptions.RequestException as exc:
            raise LLMConnectionError(
                f"Cannot connect to Gemini: {exc}"
            ) from exc
        except (ValueError, TypeError) as exc:
            raise LLMConnectionError(
                f"Gemini returned an invalid model-list response: {exc}"
            ) from exc
