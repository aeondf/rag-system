-- +goose Up
CREATE TABLE collections (
    id         uuid PRIMARY KEY DEFAULT uuidv7(),
    name       text NOT NULL UNIQUE,
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE documents (
    id                uuid PRIMARY KEY DEFAULT uuidv7(),
    collection_id     uuid NOT NULL REFERENCES collections (id),
    title             text NOT NULL,
    source_uri        text,
    active_version_id uuid,
    created_at        timestamptz NOT NULL DEFAULT now(),
    deleted_at        timestamptz
);

CREATE INDEX documents_collection_id_idx ON documents (collection_id);

CREATE TABLE document_versions (
    id          uuid PRIMARY KEY DEFAULT uuidv7(),
    document_id uuid NOT NULL REFERENCES documents (id),
    sha256      text NOT NULL,
    storage_key text NOT NULL,
    mime_type   text NOT NULL,
    size_bytes  bigint NOT NULL,
    created_at  timestamptz NOT NULL DEFAULT now(),
    UNIQUE (document_id, sha256),
    UNIQUE (document_id, id)
);

-- Активной может быть только версия этого же документа, для этого и нужен UNIQUE (document_id, id).
ALTER TABLE documents
    ADD CONSTRAINT documents_active_version_fkey
    FOREIGN KEY (id, active_version_id) REFERENCES document_versions (document_id, id);

-- +goose Down
ALTER TABLE documents DROP CONSTRAINT documents_active_version_fkey;
DROP TABLE document_versions;
DROP TABLE documents;
DROP TABLE collections;
