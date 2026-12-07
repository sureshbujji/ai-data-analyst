from ai_data_analyst.memory import Memory


def test_remember_and_recall(tmp_path):
    memory = Memory(tmp_path / "memory.json")
    memory.remember("total revenue by region", "/tmp/r1.md", "East leads", {"total_revenue": 1.0})
    memory.remember("monthly sales trend", "/tmp/r2.md", "October best", {})
    hits = memory.recall("revenue by region")
    assert len(hits) == 1
    assert hits[0].question == "total revenue by region"


def test_recall_no_match(tmp_path):
    memory = Memory(tmp_path / "memory.json")
    memory.remember("total revenue", "/tmp/r1.md", "s", {})
    assert memory.recall("employee headcount") == []


def test_recall_empty_question(tmp_path):
    memory = Memory(tmp_path / "memory.json")
    memory.remember("total revenue", "/tmp/r1.md", "s", {})
    assert memory.recall("the") == []


def test_recent_ordering(tmp_path):
    memory = Memory(tmp_path / "memory.json")
    for i in range(3):
        memory.remember(f"q{i}", f"/tmp/r{i}.md", "s", {})
    recent = memory.recent(2)
    assert [e.question for e in recent] == ["q2", "q1"]


def test_persistence_round_trip(tmp_path):
    path = tmp_path / "memory.json"
    memory = Memory(path)
    memory.remember("total revenue", "/tmp/r1.md", "s", {"total_revenue": 5.0})
    reloaded = Memory(path)
    assert len(reloaded.entries) == 1
    assert reloaded.entries[0].key_numbers["total_revenue"] == 5.0


def test_corrupt_store_resets(tmp_path):
    path = tmp_path / "memory.json"
    path.write_text("{not json")
    memory = Memory(path)
    assert memory.entries == []
    memory.remember("q", "/tmp/r.md", "s", {})
    assert len(Memory(path).entries) == 1
