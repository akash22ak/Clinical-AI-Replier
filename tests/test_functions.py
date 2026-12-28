"""Messages, files and demo data."""
import base64
import io
import zipfile

import pytest

from app import functions as f
from app import seed
from app.data import FileIn, Message, MessageStatus


def test_status_and_history_change_together():
    f.insert_message(Message(message_id="M1", patient_id="P001", text="x"))
    f.update_message("M1", {}, new_status=MessageStatus.HITL_PENDING)
    m = f.get_message("M1")
    assert m.status == MessageStatus.HITL_PENDING
    assert [e.status for e in m.status_history] == ["PENDING", "HITL_PENDING"]


def test_seeding_again_adds_nothing_and_keeps_changes(db):
    db["doctors"].update_one({"doctor_id": "D002"}, {"$set": {"name": "Dr. Changed"}})
    f.set_patient_preference("P002", "D003", None)
    seed.seed()
    seed.seed()
    assert db["appointments"].count_documents({}) == 1
    assert (db["patients"].count_documents({}), db["doctors"].count_documents({})) == (3, 8)
    assert db["doctors"].find_one({"doctor_id": "D002"})["name"] == "Dr. Changed"
    assert f.get_patient("P002").preferred_doctor_id == "D003"


# --- files --------------------------------------------------------------------

def office(*names):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        for n in names:
            z.writestr(n, "x")
    return out.getvalue()


OLE = bytes.fromhex("d0cf11e0a1b11ae1") + b"\0" * 100
PNG = b"\x89PNG\r\n\x1a\nrest"


def file_in(name, data):
    return FileIn(name=name, data=base64.b64encode(data).decode())


@pytest.mark.parametrize("name,data,kind,saved_as", [
    ("a.png", PNG, "image/png", "a.png"), ("photo.JPEG", b"\xff\xd8\xff1", "image/jpeg", "photo.JPEG"),
    ("a.webp", b"RIFF1234WEBPVP8 ", "image/webp", "a.webp"), ("blood test.pdf", b"%PDF-1.7", "application/pdf", "blood test.pdf"),
    ("old.doc", OLE + "WordDocument".encode("utf-16-le"), "application/msword", "old.doc"),
    ("new.docx", office("word/document.xml"), "wordprocessingml", "new.docx"),
    ("रिपोर्ट.pdf", b"%PDF-1.7", "application/pdf", "रिपोर्ट.pdf"),
    ("scan.exe", b"%PDF-1.7", "application/pdf", "scan.exe.pdf"),            # the content decides
    ("..\\..\\[x](http://a).pdf", b"%PDF-1.7", "application/pdf", "_..__x_(http___a).pdf"),
    ("a\u202egpj.png", PNG, "image/png", "a_gpj.png"), ("", PNG, "image/png", "file.png"),
])
def test_files_are_recognised_by_their_content(name, data, kind, saved_as):
    saved, = f.save_files([file_in(name, data)], "P001", "M1")
    assert kind in saved.content_type and saved.name == saved_as and saved.size == len(data)
    stored = f.get_file(saved.file_id)
    assert (stored.data, stored.patient_id, stored.message_id) == (data, "P001", "M1")


@pytest.mark.parametrize("name,data", [
    ("virus.pdf", b"MZ\x90"), ("page.png", b"<html><script>"), ("empty.pdf", b""), ("sheet.xls", OLE),
    ("sheet.docx", office("xl/workbook.xml")), ("macro.docx", office("word/document.xml", "word/vbaProject.bin")),
    ("broken.docx", b"PK\x03\x04 nothing"),
])
def test_other_files_are_refused_and_nothing_is_saved(name, data):
    with pytest.raises(f.FileError, match="can't be used"):
        f.save_files([file_in("ok.png", PNG), file_in(name, data)], "P001", "M1")
    assert f.list_patient_files("P001") == []


def test_file_limits(monkeypatch):
    with pytest.raises(f.FileError, match="at most 5"):
        f.read_files([file_in("a.png", PNG)] * 6, "P001", "M1")
    with pytest.raises(f.FileError, match="complete"):
        f.read_files([FileIn(name="a.png", data="not base64!")], "P001", "M1")
    f.read_files([file_in("a.png", PNG + b"0" * (10 * 1024 * 1024 - len(PNG)))], "P001", "M1")
    with pytest.raises(f.FileError, match="larger than 10 MB"):
        f.read_files([file_in("a.png", PNG + b"0" * 10 * 1024 * 1024)], "P001", "M1")


def test_patients_list_only_their_own_files():
    f.save_files([file_in("a.png", PNG), file_in("b.pdf", b"%PDF-")], "P001", "M1")
    f.save_files([file_in("c.png", PNG)], "P002", "M2")
    assert {x.name for x in f.list_patient_files("P001")} == {"a.png", "b.pdf"}
