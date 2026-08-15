from rag.chunker import chunk_markdown


def test_split_on_headings():
    text = "# Alpha\n\nalpha body text here\n\n# Beta\n\nbeta body text here"
    chunks = chunk_markdown(text, "Doc", max_chars=2000, overlap_chars=64)
    assert [c.section for c in chunks] == ["Alpha", "Beta"]
    assert "alpha body" in chunks[0].text
    assert "beta body" in chunks[1].text


def test_long_section_windows_with_overlap():
    sentence = "This is one complete sentence about retrieval quality. "
    text = "# Section\n\n" + sentence * 60
    chunks = chunk_markdown(text, "Doc", max_chars=400, overlap_chars=80)
    assert len(chunks) > 1
    first_words = set(chunks[0].text.split())
    second_words = set(chunks[1].text.split())
    overlap_words = {"retrieval", "quality", "sentence", "about"}
    assert first_words & second_words & overlap_words


def test_single_long_sentence_hard_split():
    text = "word " * 500
    chunks = chunk_markdown(text, "Doc", max_chars=200, overlap_chars=50)
    assert len(chunks) > 1
    assert all(len(c.text) <= 200 for c in chunks)


def test_empty_text_yields_no_chunks():
    assert chunk_markdown("", "Doc", 1600, 256) == []
    assert chunk_markdown("   \n\n  ", "Doc", 1600, 256) == []


def test_plain_text_without_headings():
    chunks = chunk_markdown("no headings here at all", "Doc", 1600, 256)
    assert len(chunks) == 1
    assert chunks[0].section == "Doc"
