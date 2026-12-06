import pytest

from image_cleaner.config import Settings, load_settings


def test_defaults_without_a_file():
    assert load_settings(None) == Settings()


def test_partial_file_keeps_other_defaults(tmp_path):
    path = tmp_path / "s.toml"
    path.write_text("growth_radius = 3\nlow_ratio = 1\ndrop_rust = false\n")
    settings = load_settings(path)
    assert settings.growth_radius == 3
    assert settings.low_ratio == 1.0
    assert settings.drop_rust is False
    assert settings.min_component_area == Settings().min_component_area


def test_unknown_key_is_refused(tmp_path):
    path = tmp_path / "s.toml"
    path.write_text("growth = 3\n")
    with pytest.raises(ValueError, match="unknown setting"):
        load_settings(path)


@pytest.mark.parametrize("line", ["growth_radius = 2.5", "drop_rust = 1", "growth_radius = true"])
def test_wrong_type_is_refused(tmp_path, line):
    path = tmp_path / "s.toml"
    path.write_text(line + "\n")
    with pytest.raises(ValueError, match="must be"):
        load_settings(path)


def test_toml_round_trip(tmp_path):
    path = tmp_path / "s.toml"
    path.write_text(Settings().to_toml())
    assert load_settings(path) == Settings()


def test_settings_built_in_code_are_checked_too():
    assert Settings(low_ratio=1).low_ratio == 1.0
    with pytest.raises(ValueError, match="must be int"):
        Settings(growth_radius=True)


def test_fingerprint_changes_with_settings():
    assert Settings().fingerprint() == Settings().fingerprint()
    assert Settings().fingerprint() != Settings(growth_radius=2).fingerprint()
