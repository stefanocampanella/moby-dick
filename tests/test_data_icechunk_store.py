# SPDX-FileCopyrightText: 2026 Stefano Campanella
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS-IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Tests of reading Icechunk repositories (mobydick.data.icechunk_store): refs, storage and undecoded values."""

import types

import numpy as np
import pytest

from mobydick.data import icechunk_store


class TestInputs:
  @pytest.fixture(scope="class")
  def versions(self, inputs, tmp_path_factory, write_repository) -> tuple[str, list[str]]:
    """A dataset repository with two snapshots on main (zos + 1 in the second), a tag on the first and a branch."""
    import icechunk

    path = tmp_path_factory.mktemp("versions") / "dataset"
    first = write_repository(path, {None: inputs[0]}, "first")
    repository = icechunk.Repository.open(icechunk.local_filesystem_storage(str(path)))
    session = repository.writable_session("main")
    (inputs[0][["zos"]] + 1).to_zarr(session.store, zarr_format=3, consolidated=False, mode="a")
    second = session.commit("second")
    repository.create_tag("v1", first)
    repository.create_branch("old", first)
    return str(path), [first, second]

  @pytest.mark.parametrize(("ref", "version"), [("main", 1), ("v1", 0), ("old", 0), (None, 0)])
  def test_read_session_resolves_branches_tags_and_snapshots(self, versions, inputs, ref, version):
    """A ref is a branch, a tag or a snapshot id (None here: the first snapshot's id); the session is at it."""
    path, snapshots = versions
    session = icechunk_store.read_session(path, snapshots[0] if ref is None else ref)
    assert session.snapshot_id == snapshots[version]
    zos = icechunk_store.open_input(session)["zos"].values
    np.testing.assert_array_equal(zos, inputs[0]["zos"].values + version)

  def test_unknown_ref_fails(self, versions):
    """A ref that is no branch, tag or snapshot id fails."""
    with pytest.raises(Exception, match="(?i)snapshot|ref|invalid|not found"):
      icechunk_store.read_session(versions[0], "nonexistent")

  def test_s3_region(self, monkeypatch):
    """S3 repositories are opened anonymously in the given region: the S3 client fails without one where the
    environment sets none."""
    import icechunk

    calls = []
    repository = types.SimpleNamespace(list_branches=lambda: ["main"], readonly_session=lambda branch: branch)
    monkeypatch.setattr(icechunk, "s3_storage", lambda **kwargs: calls.append(kwargs))
    monkeypatch.setattr(icechunk.Repository, "open", lambda storage: repository)
    assert icechunk_store.read_session("s3://bucket/some/prefix/", region="eu-south-1") == "main"
    assert calls == [{"bucket": "bucket", "prefix": "some/prefix", "region": "eu-south-1", "anonymous": True}]

  def test_only_local_paths_and_s3(self):
    """Locations other than a local path or s3://bucket/prefix are rejected."""
    with pytest.raises(ValueError, match="s3://bucket/prefix"):
      icechunk_store.read_session("gs://bucket/prefix")


def test_open_input_keeps_values_undecoded(input_paths, inputs):
  """Inputs are read undecoded (the sea fraction stays float32, NaN fills stay NaN), with time decoded and the cell
  bounds as coordinates."""
  dataset = icechunk_store.open_input(icechunk_store.read_session(input_paths[0]))
  assert dataset["seafrac"].dtype == np.float32
  assert {"lat_bnds", "lon_bnds", "depth_bnds"} <= set(dataset.coords)
  assert np.issubdtype(dataset["time"].dtype, np.datetime64)
  np.testing.assert_array_equal(dataset["thetao"].values, inputs[0]["thetao"].values)
