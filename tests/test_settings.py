from dent import settings as settings_mod


def test_old_bare_keys_are_migrated(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text('''{"base_model": "qwen35-9b-q6", "higher_model": "qwen36-35b-a3b-ud-q4",
      "image_model": "zimage-turbo-q5", "profile": "recommended"}''')
    s = settings_mod.load(path)
    assert s.base_model == "catalog:qwen35-9b-q6"
    assert s.higher_model == "catalog:qwen36-35b-a3b-ud-q4"
    assert s.image_model == "catalog:klein-q5"  # older image picks move to the one image model
    assert s.profile is None


def test_current_refs_are_left_alone(tmp_path):
    path = tmp_path / "settings.json"
    s = settings_mod.Settings(base_model="path:/x/m.gguf", profile="Mine",
                              saved_configs=[{"name": "Mine", "base": "path:/x/m.gguf", "higher": None, "image": None}])
    settings_mod.save(s, path)
    loaded = settings_mod.load(path)
    assert loaded.base_model == "path:/x/m.gguf"
    assert loaded.profile == "Mine"
