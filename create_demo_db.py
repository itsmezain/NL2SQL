"""
Advanced University Database for PremSQL / NL2SQL Playground Demo.
16 Tables + 2 Views covering complex SQL patterns:
  - Multi-table JOINs, GROUP BY/HAVING, Window Functions,
    Subqueries, CTEs, Date comparisons, Aggregations
"""

import sqlite3
import os

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "demo_university.db")


def create_database():
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.executescript("""
    PRAGMA foreign_keys = ON;

    CREATE TABLE departments (
        dept_id           INTEGER PRIMARY KEY AUTOINCREMENT,
        dept_name         TEXT    NOT NULL UNIQUE,
        hod_name          TEXT,
        established_year  INTEGER,
        budget            REAL,
        location          TEXT,
        contact_email     TEXT,
        num_labs          INTEGER
    );

    CREATE TABLE programs (
        program_id     INTEGER PRIMARY KEY AUTOINCREMENT,
        program_name   TEXT NOT NULL UNIQUE,
        degree_type    TEXT NOT NULL,
        duration_years INTEGER,
        dept_id        INTEGER,
        total_seats    INTEGER,
        FOREIGN KEY (dept_id) REFERENCES departments(dept_id)
    );

    CREATE TABLE academic_semesters (
        sem_id        INTEGER PRIMARY KEY AUTOINCREMENT,
        sem_label     TEXT NOT NULL UNIQUE,
        start_date    TEXT,
        end_date      TEXT,
        academic_year TEXT
    );

    CREATE TABLE students (
        student_id       INTEGER PRIMARY KEY AUTOINCREMENT,
        first_name       TEXT NOT NULL,
        last_name        TEXT NOT NULL,
        email            TEXT UNIQUE,
        phone            TEXT,
        gender           TEXT,
        dob              TEXT,
        dept_id          INTEGER,
        program_id       INTEGER,
        enrollment_year  INTEGER,
        current_semester INTEGER,
        cgpa             REAL,
        city             TEXT,
        state            TEXT,
        category         TEXT,
        is_hosteller     INTEGER DEFAULT 0,
        has_scholarship  INTEGER DEFAULT 0,
        FOREIGN KEY (dept_id)    REFERENCES departments(dept_id),
        FOREIGN KEY (program_id) REFERENCES programs(program_id)
    );

    CREATE TABLE faculty (
        faculty_id       INTEGER PRIMARY KEY AUTOINCREMENT,
        first_name       TEXT NOT NULL,
        last_name        TEXT NOT NULL,
        email            TEXT UNIQUE,
        dept_id          INTEGER,
        designation      TEXT,
        specialization   TEXT,
        experience_years INTEGER,
        salary           REAL,
        joining_date     TEXT,
        is_phd           INTEGER DEFAULT 1,
        FOREIGN KEY (dept_id) REFERENCES departments(dept_id)
    );

    CREATE TABLE courses (
        course_id     INTEGER PRIMARY KEY AUTOINCREMENT,
        course_code   TEXT UNIQUE NOT NULL,
        course_name   TEXT NOT NULL,
        credits       INTEGER,
        dept_id       INTEGER,
        course_type   TEXT,
        max_capacity  INTEGER,
        teaching_mode TEXT,
        FOREIGN KEY (dept_id) REFERENCES departments(dept_id)
    );

    CREATE TABLE faculty_courses (
        fc_id      INTEGER PRIMARY KEY AUTOINCREMENT,
        faculty_id INTEGER,
        course_id  INTEGER,
        sem_id     INTEGER,
        FOREIGN KEY (faculty_id) REFERENCES faculty(faculty_id),
        FOREIGN KEY (course_id)  REFERENCES courses(course_id),
        FOREIGN KEY (sem_id)     REFERENCES academic_semesters(sem_id)
    );

    CREATE TABLE enrollments (
        enrollment_id  INTEGER PRIMARY KEY AUTOINCREMENT,
        student_id     INTEGER,
        course_id      INTEGER,
        sem_id         INTEGER,
        grade          TEXT,
        marks          INTEGER,
        attendance_pct REAL,
        status         TEXT DEFAULT 'Completed',
        FOREIGN KEY (student_id) REFERENCES students(student_id),
        FOREIGN KEY (course_id)  REFERENCES courses(course_id),
        FOREIGN KEY (sem_id)     REFERENCES academic_semesters(sem_id)
    );

    CREATE TABLE scholarships (
        scholarship_id   INTEGER PRIMARY KEY AUTOINCREMENT,
        scholarship_name TEXT NOT NULL,
        provider         TEXT,
        amount           REAL,
        category         TEXT
    );

    CREATE TABLE student_scholarships (
        ss_id          INTEGER PRIMARY KEY AUTOINCREMENT,
        student_id     INTEGER,
        scholarship_id INTEGER,
        awarded_year   INTEGER,
        FOREIGN KEY (student_id)     REFERENCES students(student_id),
        FOREIGN KEY (scholarship_id) REFERENCES scholarships(scholarship_id)
    );

    CREATE TABLE hostels (
        hostel_id   INTEGER PRIMARY KEY AUTOINCREMENT,
        hostel_name TEXT NOT NULL,
        gender      TEXT,
        capacity    INTEGER,
        warden_name TEXT
    );

    CREATE TABLE hostel_allotments (
        allotment_id   INTEGER PRIMARY KEY AUTOINCREMENT,
        student_id     INTEGER UNIQUE,
        hostel_id      INTEGER,
        room_no        TEXT,
        allotment_year INTEGER,
        FOREIGN KEY (student_id) REFERENCES students(student_id),
        FOREIGN KEY (hostel_id)  REFERENCES hostels(hostel_id)
    );

    CREATE TABLE fees (
        fee_id       INTEGER PRIMARY KEY AUTOINCREMENT,
        student_id   INTEGER,
        sem_id       INTEGER,
        total_amount REAL,
        paid_amount  REAL,
        due_date     TEXT,
        paid_date    TEXT,
        status       TEXT,
        FOREIGN KEY (student_id) REFERENCES students(student_id),
        FOREIGN KEY (sem_id)     REFERENCES academic_semesters(sem_id)
    );

    CREATE TABLE research_projects (
        project_id     INTEGER PRIMARY KEY AUTOINCREMENT,
        title          TEXT NOT NULL,
        faculty_id     INTEGER,
        dept_id        INTEGER,
        funding_agency TEXT,
        grant_amount   REAL,
        start_year     INTEGER,
        end_year       INTEGER,
        status         TEXT,
        FOREIGN KEY (faculty_id) REFERENCES faculty(faculty_id),
        FOREIGN KEY (dept_id)    REFERENCES departments(dept_id)
    );

    CREATE TABLE placements (
        placement_id   INTEGER PRIMARY KEY AUTOINCREMENT,
        student_id     INTEGER UNIQUE,
        company_name   TEXT,
        role           TEXT,
        package_lpa    REAL,
        placement_year INTEGER,
        placement_type TEXT,
        city           TEXT,
        FOREIGN KEY (student_id) REFERENCES students(student_id)
    );

    CREATE TABLE library_records (
        record_id   INTEGER PRIMARY KEY AUTOINCREMENT,
        student_id  INTEGER,
        book_title  TEXT,
        issue_date  TEXT,
        return_date TEXT,
        fine_amount REAL DEFAULT 0,
        FOREIGN KEY (student_id) REFERENCES students(student_id)
    );

    CREATE VIEW vw_student_summary AS
    SELECT
        s.student_id,
        s.first_name || ' ' || s.last_name AS full_name,
        s.gender, s.cgpa, s.city, s.state, s.category,
        s.enrollment_year, s.current_semester,
        d.dept_name, p.program_name, p.degree_type,
        s.is_hosteller, s.has_scholarship
    FROM students s
    JOIN departments d ON s.dept_id    = d.dept_id
    JOIN programs    p ON s.program_id = p.program_id;

    CREATE VIEW vw_enrollment_details AS
    SELECT
        e.enrollment_id,
        s.first_name || ' ' || s.last_name AS student_name,
        c.course_code, c.course_name, c.credits, c.course_type,
        a.sem_label, e.grade, e.marks, e.attendance_pct, e.status,
        d.dept_name
    FROM enrollments e
    JOIN students           s ON e.student_id = s.student_id
    JOIN courses            c ON e.course_id  = c.course_id
    JOIN academic_semesters a ON e.sem_id      = a.sem_id
    JOIN departments        d ON s.dept_id     = d.dept_id;
    """)

    # ── departments ──────────────────────────────────────────────────────────
    cursor.executemany(
        "INSERT OR IGNORE INTO departments (dept_name,hod_name,established_year,budget,location,contact_email,num_labs) VALUES (?,?,?,?,?,?,?)",
        [
            ("Computer Science",        "Dr. Rajesh Kumar",  1990, 4500000, "Block-A", "cs@univ.edu",   6),
            ("Mathematics",             "Dr. Sunita Sharma", 1985, 2000000, "Block-B", "math@univ.edu", 2),
            ("Physics",                 "Dr. Anil Verma",    1988, 2500000, "Block-C", "phy@univ.edu",  3),
            ("Electronics",             "Dr. Priya Singh",   1995, 3000000, "Block-D", "ece@univ.edu",  4),
            ("Statistics",              "Dr. Manoj Gupta",   1992, 1800000, "Block-B", "stat@univ.edu", 2),
            ("Information Technology",  "Dr. Seema Rao",     2000, 3500000, "Block-A", "it@univ.edu",   5),
            ("Artificial Intelligence", "Dr. Vivek Nair",    2018, 5000000, "Block-E", "ai@univ.edu",   4),
        ])

    # ── programs ─────────────────────────────────────────────────────────────
    cursor.executemany(
        "INSERT OR IGNORE INTO programs (program_name,degree_type,duration_years,dept_id,total_seats) VALUES (?,?,?,?,?)",
        [
            ("MCA",             "Masters",   3, 1, 60),
            ("M.Sc CS",         "Masters",   2, 1, 40),
            ("B.Sc Math",       "Bachelors", 3, 2, 60),
            ("M.Sc Statistics", "Masters",   2, 5, 30),
            ("M.Sc Physics",    "Masters",   2, 3, 30),
            ("B.Tech ECE",      "Bachelors", 4, 4, 60),
            ("M.Tech AI",       "Masters",   2, 7, 25),
            ("Ph.D CS",         "Doctorate", 4, 1, 10),
        ])

    # ── academic_semesters ───────────────────────────────────────────────────
    cursor.executemany(
        "INSERT OR IGNORE INTO academic_semesters (sem_label,start_date,end_date,academic_year) VALUES (?,?,?,?)",
        [
            ("2022-Fall",   "2022-07-01", "2022-11-30", "2022-23"),
            ("2023-Spring", "2023-01-01", "2023-05-31", "2022-23"),
            ("2023-Fall",   "2023-07-01", "2023-11-30", "2023-24"),
            ("2024-Spring", "2024-01-01", "2024-05-31", "2023-24"),
            ("2024-Fall",   "2024-07-01", "2024-11-30", "2024-25"),
            ("2025-Spring", "2025-01-01", "2025-05-31", "2024-25"),
            ("2025-Fall",   "2025-07-01", "2025-11-30", "2025-26"),
        ])

    # ── students ─────────────────────────────────────────────────────────────
    cursor.executemany(
        "INSERT OR IGNORE INTO students "
        "(first_name,last_name,email,phone,gender,dob,dept_id,program_id,"
        "enrollment_year,current_semester,cgpa,city,state,category,is_hosteller,has_scholarship) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        [
            ("Aarav",    "Sharma",     "aarav.sharma@univ.edu",    "9876543201", "Male",   "2002-05-12", 1, 1, 2024, 2,  8.5, "Allahabad",  "UP",            "General", 1, 0),
            ("Priya",    "Patel",      "priya.patel@univ.edu",     "9876543202", "Female", "2001-08-20", 1, 1, 2024, 2,  9.1, "Lucknow",    "UP",            "OBC",     0, 1),
            ("Rahul",    "Singh",      "rahul.singh@univ.edu",     "9876543203", "Male",   "2000-03-15", 1, 1, 2023, 4,  7.8, "Varanasi",   "UP",            "General", 1, 0),
            ("Sneha",    "Gupta",      "sneha.gupta@univ.edu",     "9876543204", "Female", "2002-11-05", 2, 3, 2024, 2,  8.9, "Allahabad",  "UP",            "General", 0, 1),
            ("Vikram",   "Yadav",      "vikram.yadav@univ.edu",    "9876543205", "Male",   "2000-07-22", 1, 1, 2023, 4,  7.2, "Kanpur",     "UP",            "OBC",     1, 0),
            ("Ananya",   "Mishra",     "ananya.mishra@univ.edu",   "9876543206", "Female", "2002-02-18", 3, 5, 2024, 2,  8.7, "Delhi",      "Delhi",         "General", 0, 0),
            ("Rohit",    "Kumar",      "rohit.kumar@univ.edu",     "9876543207", "Male",   "2000-09-30", 4, 6, 2021, 6,  7.5, "Patna",      "Bihar",         "SC",      1, 1),
            ("Kavita",   "Verma",      "kavita.verma@univ.edu",    "9876543208", "Female", "2002-04-14", 1, 1, 2024, 2,  9.3, "Allahabad",  "UP",            "General", 0, 1),
            ("Amit",     "Tiwari",     "amit.tiwari@univ.edu",     "9876543209", "Male",   "2001-12-01", 2, 3, 2023, 4,  8.1, "Lucknow",    "UP",            "General", 1, 0),
            ("Neha",     "Jain",       "neha.jain@univ.edu",       "9876543210", "Female", "2002-06-25", 5, 4, 2024, 2,  8.4, "Jaipur",     "Rajasthan",     "OBC",     0, 1),
            ("Saurabh",  "Pandey",     "saurabh.pandey@univ.edu",  "9876543211", "Male",   "2003-01-10", 1, 1, 2025, 1,  7.0, "Allahabad",  "UP",            "General", 1, 0),
            ("Deepa",    "Agarwal",    "deepa.agarwal@univ.edu",   "9876543212", "Female", "2003-03-22", 3, 5, 2025, 1,  7.5, "Varanasi",   "UP",            "General", 0, 0),
            ("Manish",   "Dubey",      "manish.dubey@univ.edu",    "9876543213", "Male",   "2000-10-05", 1, 1, 2023, 4,  6.9, "Kanpur",     "UP",            "OBC",     1, 0),
            ("Pooja",    "Chaudhary",  "pooja.chaudhary@univ.edu", "9876543214", "Female", "2002-08-17", 4, 6, 2022, 6,  8.0, "Delhi",      "Delhi",         "General", 0, 0),
            ("Arjun",    "Reddy",      "arjun.reddy@univ.edu",     "9876543215", "Male",   "2002-05-29", 1, 2, 2024, 2,  7.6, "Hyderabad",  "Telangana",     "General", 1, 0),
            ("Sakshi",   "Saxena",     "sakshi.saxena@univ.edu",   "9876543216", "Female", "2001-07-11", 2, 3, 2024, 2,  9.0, "Allahabad",  "UP",            "General", 0, 1),
            ("Kunal",    "Mehta",      "kunal.mehta@univ.edu",     "9876543217", "Male",   "2000-02-28", 5, 4, 2023, 4,  7.3, "Mumbai",     "Maharashtra",   "General", 1, 0),
            ("Ritu",     "Srivastava", "ritu.srivastava@univ.edu", "9876543218", "Female", "2003-04-16", 1, 1, 2025, 1,  0.0, "Allahabad",  "UP",            "SC",      1, 1),
            ("Vivek",    "Chauhan",    "vivek.chauhan@univ.edu",   "9876543219", "Male",   "2002-09-07", 3, 5, 2024, 2,  8.2, "Lucknow",    "UP",            "General", 0, 0),
            ("Swati",    "Tripathi",   "swati.tripathi@univ.edu",  "9876543220", "Female", "2000-11-23", 1, 1, 2023, 4,  8.8, "Allahabad",  "UP",            "General", 0, 1),
            ("Harsh",    "Agrawal",    "harsh.agrawal@univ.edu",   "9876543221", "Male",   "2001-06-15", 7, 7, 2024, 2,  8.6, "Lucknow",    "UP",            "General", 1, 0),
            ("Divya",    "Nair",       "divya.nair@univ.edu",      "9876543222", "Female", "2001-03-08", 7, 7, 2024, 2,  9.2, "Kochi",      "Kerala",        "General", 0, 1),
            ("Nikhil",   "Joshi",      "nikhil.joshi@univ.edu",    "9876543223", "Male",   "2000-08-19", 1, 8, 2021, 8,  8.0, "Pune",       "Maharashtra",   "General", 1, 0),
            ("Preeti",   "Rao",        "preeti.rao@univ.edu",      "9876543224", "Female", "2002-12-30", 6, 2, 2024, 2,  8.3, "Bangalore",  "Karnataka",     "OBC",     0, 0),
            ("Siddharth","Verma",      "siddharth.verma@univ.edu", "9876543225", "Male",   "2001-04-21", 6, 2, 2023, 4,  7.9, "Agra",       "UP",            "General", 1, 0),
            ("Anjali",   "Shukla",     "anjali.shukla@univ.edu",   "9876543226", "Female", "2000-07-14", 1, 1, 2022, 6,  8.4, "Allahabad",  "UP",            "General", 0, 1),
            ("Pankaj",   "Misra",      "pankaj.misra@univ.edu",    "9876543227", "Male",   "2002-01-25", 5, 4, 2024, 2,  7.7, "Gorakhpur",  "UP",            "OBC",     1, 0),
            ("Tanya",    "Kapoor",     "tanya.kapoor@univ.edu",    "9876543228", "Female", "2001-09-03", 1, 2, 2023, 4,  9.4, "Delhi",      "Delhi",         "General", 0, 1),
            ("Mohit",    "Bansal",     "mohit.bansal@univ.edu",    "9876543229", "Male",   "2000-05-17", 4, 6, 2021, 6,  7.1, "Jaipur",     "Rajasthan",     "General", 1, 0),
            ("Ishita",   "Gupta",      "ishita.gupta@univ.edu",    "9876543230", "Female", "2003-02-14", 7, 7, 2025, 1,  0.0, "Noida",      "UP",            "General", 0, 0),
        ])

    # ── faculty ──────────────────────────────────────────────────────────────
    cursor.executemany(
        "INSERT OR IGNORE INTO faculty "
        "(first_name,last_name,email,dept_id,designation,specialization,experience_years,salary,joining_date,is_phd) "
        "VALUES (?,?,?,?,?,?,?,?,?,?)",
        [
            ("Dr. Rajesh", "Kumar",   "rajesh.kumar@univ.edu",    1, "Professor",            "Algorithms & Theory",   20, 180000, "2004-07-01", 1),
            ("Dr. Meena",  "Sharma",  "meena.sharma@univ.edu",    1, "Associate Professor",   "Database Systems",      15, 140000, "2009-07-01", 1),
            ("Dr. Arun",   "Joshi",   "arun.joshi@univ.edu",      1, "Assistant Professor",   "Machine Learning",       8, 100000, "2016-08-01", 1),
            ("Dr. Sunita", "Sharma",  "sunita.sharma@univ.edu",   2, "Professor",            "Applied Mathematics",    22, 175000, "2002-07-01", 1),
            ("Dr. Anil",   "Verma",   "anil.verma@univ.edu",      3, "Professor",            "Quantum Physics",        18, 170000, "2006-07-01", 1),
            ("Dr. Priya",  "Singh",   "priya.singh@univ.edu",     4, "Professor",            "VLSI Design",            16, 165000, "2008-07-01", 1),
            ("Dr. Manoj",  "Gupta",   "manoj.gupta@univ.edu",     5, "Professor",            "Biostatistics",          14, 155000, "2010-07-01", 1),
            ("Dr. Sanjay", "Patel",   "sanjay.patel@univ.edu",    1, "Assistant Professor",   "Networks & Security",    5,  95000, "2019-08-01", 1),
            ("Dr. Seema",  "Rao",     "seema.rao@univ.edu",       6, "Professor",            "Software Engineering",   17, 168000, "2007-07-01", 1),
            ("Dr. Vivek",  "Nair",    "vivek.nair@univ.edu",      7, "Professor",            "Deep Learning & NLP",    12, 200000, "2012-07-01", 1),
            ("Mr. Rohit",  "Sharma",  "rohit.faculty@univ.edu",   1, "Assistant Professor",   "Web Technologies",        4,  88000, "2020-08-01", 0),
            ("Dr. Kavya",  "Menon",   "kavya.menon@univ.edu",     7, "Associate Professor",   "Computer Vision",        10, 155000, "2014-07-01", 1),
        ])

    # ── courses ──────────────────────────────────────────────────────────────
    cursor.executemany(
        "INSERT OR IGNORE INTO courses (course_code,course_name,credits,dept_id,course_type,max_capacity,teaching_mode) VALUES (?,?,?,?,?,?,?)",
        [
            ("CS101", "Data Structures & Algorithms", 4, 1, "Core",     60, "Offline"),
            ("CS102", "Database Management Systems",  4, 1, "Core",     60, "Offline"),
            ("CS103", "Operating Systems",            3, 1, "Core",     60, "Offline"),
            ("CS104", "Computer Networks",            3, 1, "Core",     60, "Offline"),
            ("CS105", "Machine Learning",             4, 1, "Elective", 45, "Hybrid"),
            ("CS106", "Web Technologies",             3, 1, "Elective", 45, "Hybrid"),
            ("CS107", "Software Engineering",         3, 1, "Core",     60, "Offline"),
            ("CS108", "Deep Learning",                4, 7, "Elective", 30, "Hybrid"),
            ("CS109", "Natural Language Processing",  4, 7, "Elective", 30, "Online"),
            ("CS110", "Cloud Computing",              3, 6, "Elective", 45, "Online"),
            ("MA101", "Linear Algebra",               3, 2, "Core",     60, "Offline"),
            ("MA102", "Probability & Statistics",     3, 2, "Core",     60, "Offline"),
            ("MA103", "Numerical Methods",            3, 2, "Elective", 45, "Offline"),
            ("PH101", "Quantum Mechanics",            4, 3, "Core",     40, "Offline"),
            ("EC101", "Digital Electronics",          3, 4, "Core",     60, "Offline"),
            ("EC102", "Signal Processing",            3, 4, "Core",     60, "Offline"),
            ("ST101", "Statistical Methods",          3, 5, "Core",     40, "Offline"),
            ("ST102", "Data Mining",                  3, 5, "Elective", 40, "Online"),
            ("IT101", "Information Security",         3, 6, "Core",     50, "Offline"),
            ("AI101", "Artificial Intelligence",      4, 7, "Core",     40, "Offline"),
        ])

    # ── faculty_courses ───────────────────────────────────────────────────────
    cursor.executemany(
        "INSERT OR IGNORE INTO faculty_courses (faculty_id,course_id,sem_id) VALUES (?,?,?)",
        [
            (1,1,3),(1,1,5),(2,2,3),(2,2,5),(3,5,5),(3,5,7),
            (4,11,3),(4,12,5),(5,14,3),(5,14,5),(6,15,3),(6,16,5),
            (7,17,3),(7,18,5),(8,4,5),(8,19,7),(9,7,3),(9,10,7),
            (10,8,5),(10,9,7),(11,6,5),(11,6,7),(12,20,5),(12,8,7),
        ])

    # ── enrollments ──────────────────────────────────────────────────────────
    cursor.executemany(
        "INSERT OR IGNORE INTO enrollments (student_id,course_id,sem_id,grade,marks,attendance_pct,status) VALUES (?,?,?,?,?,?,?)",
        [
            (1,1,5,"A",85,82.0,"Completed"),  (1,2,5,"A+",92,90.0,"Completed"),
            (1,3,5,"A",83,78.0,"Completed"),  (1,5,7,"A",87,85.0,"Active"),
            (2,1,5,"A+",95,95.0,"Completed"), (2,2,5,"A+",93,92.0,"Completed"),
            (2,5,5,"A",88,88.0,"Completed"),  (2,8,7,"A+",96,91.0,"Active"),
            (3,1,3,"B+",78,75.0,"Completed"), (3,3,3,"A",82,80.0,"Completed"),
            (3,4,4,"B",72,70.0,"Completed"),  (3,2,5,"B+",76,74.0,"Completed"),
            (3,5,7,"B+",75,72.0,"Active"),
            (4,11,5,"A+",94,93.0,"Completed"),(4,12,5,"A",87,85.0,"Completed"),
            (4,13,7,"A",86,84.0,"Active"),
            (5,1,3,"B",70,68.0,"Completed"),  (5,2,3,"B+",75,72.0,"Completed"),
            (5,3,5,"C+",60,55.0,"Completed"), (5,4,5,"B",71,65.0,"Completed"),
            (5,5,7,"B",68,62.0,"Active"),
            (6,14,5,"A",86,83.0,"Completed"), (6,14,7,"A",88,86.0,"Active"),
            (7,15,3,"B+",77,74.0,"Completed"),(7,16,5,"B",72,70.0,"Completed"),
            (8,1,5,"A+",96,96.0,"Completed"), (8,2,5,"A+",94,94.0,"Completed"),
            (8,5,5,"A+",97,95.0,"Completed"), (8,9,7,"A+",98,96.0,"Active"),
            (9,11,3,"A",83,80.0,"Completed"), (9,12,5,"B+",79,77.0,"Completed"),
            (10,17,5,"A",85,82.0,"Completed"),(10,18,7,"A",87,84.0,"Active"),
            (13,1,3,"C+",62,58.0,"Completed"),(13,3,3,"B",71,69.0,"Completed"),
            (13,2,5,"C",55,50.0,"Completed"), (13,4,5,"C+",63,60.0,"Completed"),
            (14,15,3,"A",84,82.0,"Completed"),(14,16,7,"A",83,80.0,"Active"),
            (15,1,5,"B+",76,73.0,"Completed"),(15,2,5,"B",73,70.0,"Completed"),
            (15,5,7,"B+",78,75.0,"Active"),
            (16,11,5,"A+",91,90.0,"Completed"),(16,12,5,"A+",93,92.0,"Completed"),
            (17,17,3,"B+",74,72.0,"Completed"),(17,18,5,"B",69,65.0,"Completed"),
            (19,14,5,"A",84,81.0,"Completed"), (19,14,7,"A+",89,87.0,"Active"),
            (20,1,3,"A+",90,89.0,"Completed"), (20,5,3,"A",88,85.0,"Completed"),
            (20,2,5,"A+",91,90.0,"Completed"), (20,9,7,"A",85,83.0,"Active"),
            (21,20,5,"A",86,84.0,"Completed"), (21,8,7,"A",88,86.0,"Active"),
            (22,20,5,"A+",92,91.0,"Completed"),(22,9,7,"A+",95,93.0,"Active"),
            (23,1,1,"A",84,82.0,"Completed"),  (23,5,3,"A",87,85.0,"Completed"),
            (24,6,5,"A",83,80.0,"Completed"),  (24,10,7,"A",85,83.0,"Active"),
            (25,6,3,"B+",78,75.0,"Completed"), (25,7,5,"B+",76,74.0,"Completed"),
            (26,1,1,"A",85,83.0,"Completed"),  (26,2,3,"A",87,85.0,"Completed"),
            (26,5,5,"A+",92,90.0,"Completed"),
            (27,17,5,"B+",75,73.0,"Completed"),(27,18,7,"B+",77,75.0,"Active"),
            (28,1,3,"A+",93,92.0,"Completed"), (28,2,3,"A+",91,90.0,"Completed"),
            (28,5,5,"A+",96,95.0,"Completed"),
            (29,15,1,"B",72,70.0,"Completed"), (29,16,3,"B+",76,74.0,"Completed"),
        ])

    # ── scholarships ─────────────────────────────────────────────────────────
    cursor.executemany(
        "INSERT OR IGNORE INTO scholarships (scholarship_name,provider,amount,category) VALUES (?,?,?,?)",
        [
            ("National Merit Scholarship",   "UGC",                      25000, "Merit"),
            ("Post-Matric OBC Scholarship",  "State Government",         15000, "Government"),
            ("SC/ST Special Grant",          "Central Government",       20000, "Government"),
            ("University Excellence Award",  "University of Allahabad",  10000, "Merit"),
            ("Need-based Financial Aid",     "University Trust",          8000, "Need-based"),
        ])

    cursor.executemany(
        "INSERT OR IGNORE INTO student_scholarships (student_id,scholarship_id,awarded_year) VALUES (?,?,?)",
        [
            (2,1,2024),(4,1,2024),(8,4,2024),(10,2,2024),(16,4,2024),
            (18,3,2025),(20,1,2023),(22,1,2024),(26,4,2022),(28,4,2023),
        ])

    # ── hostels ───────────────────────────────────────────────────────────────
    cursor.executemany(
        "INSERT OR IGNORE INTO hostels (hostel_name,gender,capacity,warden_name) VALUES (?,?,?,?)",
        [
            ("Ganga Hostel",     "Male",   200, "Mr. Suresh Yadav"),
            ("Yamuna Hostel",    "Female", 150, "Mrs. Radha Devi"),
            ("Saraswati Hostel", "Female", 120, "Mrs. Anita Singh"),
            ("Vindhya Hostel",   "Male",   180, "Mr. Rajan Verma"),
        ])

    cursor.executemany(
        "INSERT OR IGNORE INTO hostel_allotments (student_id,hostel_id,room_no,allotment_year) VALUES (?,?,?,?)",
        [
            (1,1,"G-101",2024),(3,1,"G-205",2023),(5,1,"G-310",2023),
            (7,4,"V-102",2021),(9,1,"G-408",2023),(11,1,"G-112",2025),
            (13,4,"V-201",2023),(15,1,"G-305",2024),(17,4,"V-215",2023),
            (18,2,"Y-101",2025),(21,1,"G-410",2024),(23,1,"G-150",2021),
            (25,1,"G-220",2023),(27,1,"G-318",2024),(29,4,"V-105",2021),
        ])

    # ── fees ─────────────────────────────────────────────────────────────────
    cursor.executemany(
        "INSERT OR IGNORE INTO fees (student_id,sem_id,total_amount,paid_amount,due_date,paid_date,status) VALUES (?,?,?,?,?,?,?)",
        [
            (1,  5, 65000, 65000, "2024-07-31", "2024-07-25", "Paid"),
            (2,  5, 65000, 65000, "2024-07-31", "2024-07-20", "Paid"),
            (3,  3, 60000, 60000, "2023-07-31", "2023-07-28", "Paid"),
            (3,  5, 60000, 60000, "2024-07-31", "2024-08-05", "Paid"),
            (4,  5, 45000, 45000, "2024-07-31", "2024-07-22", "Paid"),
            (5,  3, 60000, 40000, "2023-07-31", None,          "Partial"),
            (6,  5, 50000, 50000, "2024-07-31", "2024-07-30", "Paid"),
            (7,  3, 55000, 55000, "2023-07-31", "2023-07-25", "Paid"),
            (8,  5, 65000, 65000, "2024-07-31", "2024-07-18", "Paid"),
            (13, 3, 60000, 30000, "2023-07-31", None,          "Partial"),
            (13, 5, 60000, 0,     "2024-07-31", None,          "Pending"),
            (15, 5, 65000, 65000, "2024-07-31", "2024-07-29", "Paid"),
            (17, 3, 45000, 45000, "2023-07-31", "2023-07-27", "Paid"),
            (20, 3, 65000, 65000, "2023-07-31", "2023-07-24", "Paid"),
            (21, 5, 70000, 70000, "2024-07-31", "2024-07-21", "Paid"),
            (22, 5, 70000, 70000, "2024-07-31", "2024-07-15", "Paid"),
            (28, 3, 65000, 65000, "2023-07-31", "2023-07-20", "Paid"),
        ])

    # ── research_projects ────────────────────────────────────────────────────
    cursor.executemany(
        "INSERT OR IGNORE INTO research_projects (title,faculty_id,dept_id,funding_agency,grant_amount,start_year,end_year,status) VALUES (?,?,?,?,?,?,?,?)",
        [
            ("Deep Learning for Medical Imaging",           3,  7, "DST",        1500000, 2022, 2025, "Ongoing"),
            ("NLP-based Query Generation System",           10, 7, "SERB",        800000, 2023, 2025, "Ongoing"),
            ("Blockchain for Academic Records",             8,  6, "AICTE",       600000, 2022, 2024, "Completed"),
            ("Quantum Computing Algorithms",                5,  3, "DST",        1200000, 2021, 2024, "Completed"),
            ("Statistical Models for COVID Analysis",       7,  5, "ICMR",        500000, 2020, 2022, "Completed"),
            ("IoT Security Protocols",                      8,  4, "DRDO",        900000, 2023, 2026, "Ongoing"),
            ("AI-based Traffic Management",                10,  7, "Smart City",  700000, 2024, 2026, "Ongoing"),
            ("Computer Vision for Crop Disease Detection", 12,  7, "ICAR",        550000, 2023, 2025, "Ongoing"),
        ])

    # ── placements ───────────────────────────────────────────────────────────
    cursor.executemany(
        "INSERT OR IGNORE INTO placements (student_id,company_name,role,package_lpa,placement_year,placement_type,city) VALUES (?,?,?,?,?,?,?)",
        [
            (3,  "TCS",           "Software Engineer",       6.5,  2025, "Campus",     "Pune"),
            (5,  "Wipro",         "Associate Engineer",       5.0,  2025, "Campus",     "Hyderabad"),
            (7,  "Infosys",       "Systems Engineer",         5.5,  2025, "Campus",     "Bangalore"),
            (9,  "Cognizant",     "Programmer Analyst",       4.5,  2025, "Campus",     "Chennai"),
            (13, "HCL",           "Software Developer",       4.0,  2025, "Campus",     "Noida"),
            (17, "Accenture",     "Associate",                4.2,  2025, "Campus",     "Mumbai"),
            (20, "Google",        "SWE-I",                   18.0,  2025, "Off-Campus", "Hyderabad"),
            (23, "Microsoft",     "SDE",                     16.5,  2024, "Off-Campus", "Hyderabad"),
            (25, "Amazon",        "SDE-I",                   14.0,  2025, "Campus",     "Bangalore"),
            (26, "Flipkart",      "SDE-I",                   15.5,  2024, "Off-Campus", "Bangalore"),
            (28, "Goldman Sachs", "Analyst",                 12.0,  2024, "Off-Campus", "Bangalore"),
            (29, "L&T",           "Engineer Trainee",         5.8,  2025, "Campus",     "Mumbai"),
            (14, "Bosch",         "Electronics Engineer",     7.0,  2025, "Campus",     "Bangalore"),
        ])

    # ── library_records ──────────────────────────────────────────────────────
    cursor.executemany(
        "INSERT OR IGNORE INTO library_records (student_id,book_title,issue_date,return_date,fine_amount) VALUES (?,?,?,?,?)",
        [
            (1,  "Introduction to Algorithms",        "2024-08-10", "2024-09-10",  0),
            (2,  "Deep Learning (Goodfellow)",         "2024-09-01", "2024-10-01",  0),
            (3,  "Database System Concepts",           "2023-08-15", "2023-09-20", 50),
            (5,  "Computer Networks (Tanenbaum)",      "2023-09-01", "2023-10-15",  0),
            (8,  "Pattern Recognition & ML",           "2024-08-05", "2024-09-05",  0),
            (13, "C Programming Language",             "2023-08-20", None,         150),
            (15, "Design Patterns (GoF)",              "2024-08-12", "2024-09-12",  0),
            (20, "Artificial Intelligence (AIMA)",     "2023-08-01", "2023-09-01",  0),
            (22, "Speech & Language Processing",       "2024-09-10", None,           0),
            (28, "The Art of Computer Programming",    "2023-07-15", "2023-08-15",   0),
        ])

    conn.commit()
    conn.close()

    print(f"[OK] Database created at: {DB_PATH}")
    print("     16 Tables + 2 Views")
    print("     7 depts | 8 programs | 7 semesters | 30 students | 12 faculty")
    print("     20 courses | 72 enrollments | 13 placements | 8 research projects")
    print("     5 scholarships | 4 hostels | 17 fee records | 10 library records")


if __name__ == "__main__":
    create_database()