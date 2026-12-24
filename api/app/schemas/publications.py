from pydantic import BaseModel, Field

MAX_PUBLICATIONS = 50


class PublicationSearchSchema(BaseModel):
    name: str | None = Field(
        None,
        description="Име на вработен на ФИНКИ, автор на трудовите",
        max_length=200,
    )
    query: str | None = Field(
        None,
        description=(
            "Тема на трудовите, на македонски или англиски (на пр. „обработка на "
            "природни јазици“)"
        ),
        max_length=500,
    )
    year_from: int | None = Field(None, description="Прва година на објавување")
    year_to: int | None = Field(None, description="Последна година на објавување")
    limit: int = Field(
        10,
        description="Најмногу трудови во одговорот",
        ge=1,
        le=MAX_PUBLICATIONS,
    )


class PublicationSchema(BaseModel):
    title: str
    year: int | None = None
    # Only the authors who work or worked at FINKI are stored.
    finki_authors: list[str]
    url: str | None = None


class PublicationSearchResultSchema(BaseModel):
    staff: str | None = None
    # How many papers match; unknown for a topic, which has no sharp border.
    total: int | None = None
    publications: list[PublicationSchema] = Field(default_factory=list)
    note: str | None = None
    error: str | None = None
    suggestions: list[str] | None = None
