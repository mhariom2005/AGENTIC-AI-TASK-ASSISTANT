"""Generate sample_data/syllabus.pdf (2 pages, 9 topics with weightage) for demos and tests."""
import sys
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

TOPICS = [("Unit 1: Data Structures and Arrays", 15), ("Unit 2: Linked Lists and Stacks", 10),
          ("Unit 3: Trees and Graphs", 20), ("Unit 4: Sorting and Searching Algorithms", 15),
          ("Unit 5: Dynamic Programming", 10), ("Unit 6: Operating System Concepts", 10),
          ("Unit 7: Database Management and SQL", 10), ("Unit 8: Computer Networks", 5),
          ("Unit 9: Software Engineering Principles", 5)]


def main(out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    c = canvas.Canvas(str(out), pagesize=A4)
    w, h = A4
    y = h - 60
    c.setFont("Helvetica-Bold", 16); c.drawString(50, y, "CS301 Core Computer Science - Course Syllabus"); y -= 30
    c.setFont("Helvetica", 11)
    for line in ("Final examination weightage by unit (total 100 marks).",
                 "Units with higher weightage should receive more preparation time.", ""):
        c.drawString(50, y, line); y -= 18
    for name, marks in TOPICS[:5]:
        c.drawString(50, y, f"{name} - weightage {marks} marks"); y -= 18
    c.showPage()
    y = h - 60
    c.setFont("Helvetica", 11)
    for name, marks in TOPICS[5:]:
        c.drawString(50, y, f"{name} - weightage {marks} marks"); y -= 18
    y -= 12
    c.drawString(50, y, "Recommended textbook: Introduction to Algorithms. Exam date: end of semester."); 
    c.save()


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "sample_data" / "syllabus.pdf")
