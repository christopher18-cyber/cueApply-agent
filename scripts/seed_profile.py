import asyncio
import sys  # CHANGED

from app.db import configure_windows_event_loop, init_db, upsert_candidate_profile
from app.state import BaseResume, CandidateProfile, EducationItem, ProjectItem


async def main() -> None:
    await init_db()
    chris_profile = CandidateProfile(
        candidate_id=sys.argv[1],  # CHANGED: your account ID
        full_name="ADEGOKE CHRISTOPHER",
        headline="Full-Stack Developer / Backend Developer / Mobile Developer / Agentic AI Developer",
        email="christopheradegoke4@gmail.com",
        phone="+234 707 081 7640",
        location="Osun State, Nigeria",
        linkedin="linkedin.com/in/christopher-adegoke-813169338",
        github="github.com/christopher18-cyber",
        portfolio_url="https://personal-website-ftpj.onrender.com/",
        remote_only=True,
        target_roles=[
            "Backend Engineer",
            "Full-Stack Engineer",
            "Software Engineer",
            "AI Engineer",
            "Mobile Developer",
        ],
        core_skills=[
            "Java", "Spring Boot", "Spring Cloud", "Node.js", "Express.js",
            "Python", "FastAPI", "LangGraph", "LangChain", "RAG",
            "React", "React Native", "TypeScript", "JavaScript",
            "PostgreSQL", "MongoDB", "SQLite", "Docker", "REST API",
        ],
        secondary_skills=[
            "FAISS", "HuggingFace", "Pydantic", "Next.js", "HTML5", "CSS3",
            "Git", "GitHub", "Postman", "AWS", "Supabase", "OpenCV", "Scikit-learn", "JWT",
        ],
        excluded_keywords=["intern", "internship", "director", "vp ", "principal", "senior", "sr.", "staff"],  # CHANGED
        min_match_score=0.2,
        max_daily_jobs=5,
        base_resume=BaseResume(
            summary=(
                "Backend-focused Full-Stack Engineer with hands-on experience building scalable RESTful APIs, "
                "distributed microservices, cross-platform mobile apps, and stateful agentic AI workflows using "
                "Java (Spring Boot), Node.js (Express.js), Python (FastAPI, LangGraph, RAG), React.js, and React Native. "
                "Adept at bridging web and mobile client state management, autonomous AI orchestration, and robust server-side data persistence."
            ),
            skill_categories={
                "Backend Frameworks": ["Java", "Spring Boot", "Spring Cloud (Microservices)", "Node.js", "Express.js", "Python (FastAPI)"],
                "AI & Agentic Frameworks": ["LangGraph", "LangChain", "RAG (Retrieval-Augmented Generation)", "FAISS", "HuggingFace", "Pydantic"],
                "Frontend & Mobile": ["React.js", "React Native", "TypeScript", "JavaScript (ES6+)", "HTML5", "CSS3"],
                "Databases & Tools": ["PostgreSQL", "MongoDB", "SQLite", "Docker", "Git", "GitHub", "Postman", "RESTful API Design"],
                "Others": ["Next.js", "Vercel", "Data Structures & Algorithms", "System Design", "AWS", "Third-Party API Integrations", "LLMs & OpenAI APIs", "Supabase"],
            },
            projects=[
                ProjectItem(
                    name="PayAgent AI",
                    tech_stack=["Java", "Spring Boot 3", "Python", "FastAPI", "LangGraph", "React", "PostgreSQL"],
                    bullets=[
                        "Engineered a stateful payment firewall for autonomous AI agents to enforce corporate spending policies and prevent unauthorized transactions.",
                        "Orchestrated multi-step agentic approval workflows using LangGraph and FastAPI alongside transactional Spring Boot REST APIs.",
                        "Integrated automated payout execution pipelines with PostgreSQL audit logging and a React administrative dashboard.",
                    ],
                ),
                ProjectItem(
                    name="Agentic RAG & Tool-Using AI Assistant",
                    tech_stack=["Python", "LangGraph", "LangChain", "FAISS", "HuggingFace", "SQLite", "Streamlit"],
                    bullets=[
                        "Engineered a stateful agentic chatbot using LangGraph and LangChain capable of dynamic tool routing and multi-turn reasoning.",
                        "Built a Retrieval-Augmented Generation (RAG) pipeline utilizing FAISS vector indexing and HuggingFace embeddings for context-grounded responses.",
                        "Implemented persistent conversation state with SQLite checkpointing and human-in-the-loop (HITL) approval interrupts for sensitive tool executions.",
                    ],
                ),
                ProjectItem(
                    name="SmartAttend: Secure Geofenced & Facial-Verified Attendance Microservice Platform",
                    tech_stack=["Java", "Spring Boot", "Spring Data JPA", "PostgreSQL", "OpenCV", "RESTful APIs", "JWT", "Docker"],
                    bullets=[
                        "Architected a secure, multi-tenant attendance backend with isolated service domains to eliminate proxy attendance and buddy-punching.",
                        "Engineered a real-time validation engine combining Haversine geofencing coordinates with facial verification algorithms to authenticate physical presence.",
                        "Implemented strict database-level unique constraints, Haversine distance checks, and device session safeguards to prevent duplicate check-ins and spoofing.",
                    ],
                ),
                ProjectItem(
                    name="Hybrid Fraud & Scam Detection API",
                    tech_stack=["Python", "FastAPI", "Scikit-learn", "Rule Engine", "RESTful APIs"],
                    bullets=[
                        "Developed a real-time scam and phishing message detection API combining a deterministic heuristic rule engine with Scikit-learn classification.",
                        "Implemented modular NLP analysis pipelines using TF-IDF, Logistic Regression, and N-gram analysis to flag phishing attempts accurately.",
                    ],
                ),
                ProjectItem(
                    name="Golf Charity Application",
                    tech_stack=["Node.js", "Express.js", "JavaScript"],
                    bullets=[
                        "Architected server-side recurring processing, core logic workflows, contribution matching rules, and active campaign aggregation.",
                        "Crafted clean REST endpoints connecting internal application queries to specialized operational metrics.",
                    ],
                ),
                ProjectItem(
                    name="Card Validation API",
                    tech_stack=["Node.js", "Express.js", "Algorithms", "API Testing"],
                    bullets=[
                        "Implemented a single-endpoint micro-utility executing high-performance data verification workflows using the Luhn Algorithm.",
                        "Designed clear HTTP error response mappings providing instant structured validation feedback.",
                    ],
                ),
                ProjectItem(
                    name="Autonomous Multi-Agent Research Pipeline",
                    tech_stack=["Python", "LangGraph", "Groq", "Tavily API", "BeautifulSoup", "Pydantic"],
                    bullets=[
                        "Architected a multi-agent research pipeline (Search, Review, Write) with active throttle-limiting safeguards and recursive execution controls.",
                        "Engineered robust web scraping fallbacks and timeout handlers to ensure fault-tolerant extractions.",
                    ],
                ),
            ],
            experience=[],
            education=[
                EducationItem(
                    degree="B.Sc. Computer Science",
                    institution="Obafemi Awolowo University (OAU), Osun State, Nigeria",
                    year=None,
                )
            ],
        ),
    )
    await upsert_candidate_profile(chris_profile)
    print("✓ Seeded candidate profile into PostgreSQL.")


if __name__ == "__main__":
    configure_windows_event_loop()
    asyncio.run(main())