# Copyright (c) 2026 OceanBase.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Knowledge base settings expose the configured embedding model name."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "plugins" / "knowledge-base"))
from pc_knowledge_base.models import KBCreate
from pc_knowledge_base.service import setup

from powercontext.builtin.plugins.storage import SQLitePluginStorage


async def _allow(*_args, **_kwargs):
    return True


async def _create_scope(*, title, summary, idempotency_key):
    return SimpleNamespace(scope_id="scope-1")


@pytest.mark.parametrize(
    ("configured", "expected"),
    [(None, "BAAI/bge-small-zh-v1.5"), ("BAAI/bge-small-en-v1.5", "BAAI/bge-small-en-v1.5")],
)
def test_settings_report_configured_embedding_model(tmp_path, monkeypatch, configured, expected):
    pytest.importorskip("fastembed")
    monkeypatch.setenv("POWERCONTEXT_KB_DATA_DIR", str(tmp_path / "data"))
    if configured is None:
        monkeypatch.delenv("POWERCONTEXT_KB_MODEL", raising=False)
    else:
        monkeypatch.setenv("POWERCONTEXT_KB_MODEL", configured)

    async def scenario():
        storage = SQLitePluginStorage(tmp_path / "plugin.db")
        ctx = SimpleNamespace(
            storage=storage,
            caller=SimpleNamespace(principal_id="service:admin"),
            scopes=SimpleNamespace(create=_create_scope),
            allowed=_allow,
            require=_allow,
        )
        try:
            kb = await setup(ctx)
            space = (await kb.default())["space_scope_id"]
            body = KBCreate(space_scope_id=space, title="Runbooks", idempotency_key="kb-1")
            created = await kb.kb_create(SimpleNamespace(body=body))
            fetched = await kb.settings_get(SimpleNamespace(scope_id=created["scope_id"]))
            listed = (await kb.kb_list(SimpleNamespace(query={"space_scope_id": [space]})))["items"]
            assert [row["value"]["embedding_model"] for row in (created, fetched, *listed)] == [expected] * 3
        finally:
            await storage.aclose()

    asyncio.run(scenario())
