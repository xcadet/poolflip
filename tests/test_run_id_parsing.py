"""Tests for run ID parsing functionality.

This module contains tests for the run ID parsing functions in common.py,
including parse_run_id_string and related functions.
"""

import os
import tempfile

import pytest

from poolflip.common import parse_run_id_string, resolve_experiment_id


@pytest.fixture
def mapping_file():
    """Create a temporary mapping file for testing."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
        f.write("name,run_id\n")
        f.write("test_exp1,1234567890abcdef\n")
        f.write("test_exp2,0987654321fedcba\n")
    yield f.name
    os.unlink(f.name)


def test_parse_run_id_string_none():
    """Test parsing None input."""
    assert parse_run_id_string(None) is None


def test_parse_run_id_string_single_raw():
    """Test parsing a single raw run ID."""
    run_id = "1234567890abcdef"
    assert parse_run_id_string(run_id) == run_id


def test_parse_run_id_string_single_named(mapping_file):
    """Test parsing a single named experiment."""
    run_id = "name:test_exp1"
    assert parse_run_id_string(run_id, mapping_file) == "1234567890abcdef"


def test_parse_run_id_string_multiple(mapping_file):
    """Test parsing multiple run IDs."""
    run_ids = "None,name:test_exp1,name:test_exp2"
    expected = [None, "1234567890abcdef", "0987654321fedcba"]
    assert parse_run_id_string(run_ids, mapping_file) == expected


def test_parse_run_id_string_invalid_named(mapping_file):
    """Test parsing an invalid named experiment."""
    with pytest.raises(ValueError, match="not found in"):
        parse_run_id_string("name:invalid_exp", mapping_file)


def test_parse_run_id_string_invalid_file():
    """Test parsing with invalid mapping file."""
    with pytest.raises(FileNotFoundError):
        parse_run_id_string("name:test_exp1", "nonexistent.csv")


def test_resolve_experiment_id_raw():
    """Test resolving a raw run ID."""
    run_id = "1234567890abcdef"
    assert resolve_experiment_id(run_id) == run_id


def test_resolve_experiment_id_named(mapping_file):
    """Test resolving a named experiment."""
    run_id = "name:test_exp1"
    assert resolve_experiment_id(run_id, mapping_file) == "1234567890abcdef"


def test_resolve_experiment_id_invalid_named(mapping_file):
    """Test resolving an invalid named experiment."""
    with pytest.raises(ValueError, match="not found in"):
        resolve_experiment_id("name:invalid_exp", mapping_file)


def test_resolve_experiment_id_invalid_file():
    """Test resolving with invalid mapping file."""
    with pytest.raises(FileNotFoundError):
        resolve_experiment_id("name:test_exp1", "nonexistent.csv")
