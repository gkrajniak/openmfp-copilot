from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, HttpUrl


class Organization(StrEnum):
    OPENMFP = "openmfp"
    PLATFORM_MESH = "platform-mesh"


class LibraryKind(StrEnum):
    UI = "ui"
    SERVER = "server"
    CLI = "cli"
    APP = "app"
    MICRO_FRONTEND = "micro-frontend"
    WORKSPACE = "workspace"


SLUG_PATTERN = r"^[a-z0-9]+(-[a-z0-9]+)*$"
DOCS_DIRECTORY = "docs"
DIRECTORY_PATTERN = r"^([a-z0-9][a-z0-9._-]*(/[a-z0-9][a-z0-9._-]*)*)?$"


class Library(BaseModel):
    model_config = ConfigDict(frozen=True)

    organization: Organization
    name: str = Field(pattern=SLUG_PATTERN, max_length=100)
    kind: LibraryKind
    repository_url: HttpUrl
    github_repository: str = Field(pattern=SLUG_PATTERN, max_length=100)
    directory: str = Field(default="", pattern=DIRECTORY_PATTERN, max_length=200)

    @property
    def docs_directory(self) -> str:
        return self.path_in_repository(DOCS_DIRECTORY)

    def path_in_repository(self, path: str) -> str:
        return f"{self.directory}/{path}" if self.directory else path
