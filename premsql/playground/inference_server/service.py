import traceback

from contextlib import asynccontextmanager
from datetime import datetime
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from premsql.logger import setup_console_logger
from premsql.agents.base import AgentBase, AgentOutput

logger = setup_console_logger("[FASTAPI-INFERENCE-SERVICE]")


class QuestionInput(BaseModel):
    question: str
    session_name: Optional[str] = None


class CreateSessionInput(BaseModel):
    session_name: str
    db_path: str


class SessionInfoResponse(BaseModel):
    status: int
    session_name: Optional[str] = None
    db_connection_uri: Optional[str] = None
    session_db_path: Optional[str] = None
    base_url: Optional[str] = None
    created_at: Optional[datetime] = None


class ChatHistoryResponse(BaseModel):
    message_id: int
    agent_output: AgentOutput


class CompletionResponse(BaseModel):
    message_id: int
    message: AgentOutput


class AgentServer:
    """
    Multi-session agent server. Supports dynamically creating new agent sessions
    for uploaded CSV/SQLite databases while keeping a default agent running.
    """

    def __init__(
        self,
        agent: AgentBase,
        url: Optional[str] = "localhost",
        port: Optional[int] = 8100,
        agent_factory: Optional[callable] = None,
    ) -> None:
        self.agents = {agent.session_name: agent}
        self.default_session = agent.session_name
        self.port = port
        self.url = url
        self.agent_factory = agent_factory
        self.app = self.create_app()

    def _get_agent(self, session_name: Optional[str] = None) -> AgentBase:
        """Get an agent by session name, defaulting to the primary agent."""
        name = session_name or self.default_session
        if name not in self.agents:
            raise HTTPException(
                status_code=404,
                detail=f"Session '{name}' not found. Available: {list(self.agents.keys())}",
            )
        return self.agents[name]

    @asynccontextmanager
    async def lifespan(self, app: FastAPI):
        logger.info("Starting up the application")
        yield
        logger.info("Shutting down the application")
        for agent in self.agents.values():
            if hasattr(agent, "cleanup"):
                await agent.cleanup()

    def create_app(self):
        app = FastAPI(lifespan=self.lifespan)
        app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )

        @app.post("/create_session")
        async def create_dynamic_session(input_data: CreateSessionInput):
            """Dynamically create a new agent session for an uploaded database."""
            if input_data.session_name in self.agents:
                # Session already exists, return its info
                agent = self.agents[input_data.session_name]
                return {
                    "status": 200,
                    "message": f"Session '{input_data.session_name}' already exists",
                    "session_name": agent.session_name,
                }

            if self.agent_factory is None:
                raise HTTPException(
                    status_code=500,
                    detail="Agent server does not support dynamic session creation (no agent_factory configured)",
                )

            try:
                db_uri = f"sqlite:///{input_data.db_path}"
                new_agent = self.agent_factory(
                    session_name=input_data.session_name,
                    db_connection_uri=db_uri,
                )
                self.agents[input_data.session_name] = new_agent
                logger.info(
                    f"Created new session '{input_data.session_name}' with DB: {input_data.db_path}"
                )
                return {
                    "status": 200,
                    "message": f"Session '{input_data.session_name}' created successfully",
                    "session_name": new_agent.session_name,
                }
            except Exception as e:
                stack_trace = traceback.format_exc()
                logger.error(stack_trace)
                raise HTTPException(
                    status_code=500,
                    detail=f"Failed to create session: {str(e)}",
                )

        @app.post("/completion", response_model=CompletionResponse)
        async def completion(input_data: QuestionInput):
            try:
                agent = self._get_agent(input_data.session_name)
                result = agent(question=input_data.question, server_mode=True)
                message_id = agent.history.get_latest_message_id()
                return CompletionResponse(
                    message=AgentOutput(**result.model_dump()), message_id=message_id
                )
            except HTTPException:
                raise
            except Exception as e:
                stack_trace = traceback.format_exc()
                logger.error(stack_trace)
                logger.error(f"Error processing query: {str(e)}")
                raise HTTPException(
                    status_code=500, detail=f"Error processing query: {str(e)}"
                )

        @app.get("/chat_history/{message_id}", response_model=ChatHistoryResponse)
        async def get_chat_history(message_id: int, session_name: Optional[str] = None):
            try:
                agent = self._get_agent(session_name)
                exit_output = agent.history.get_by_message_id(
                    message_id=message_id
                )
                if exit_output is None:
                    raise HTTPException(
                        status_code=404,
                        detail=f"Message with ID {message_id} not found",
                    )
                agent_output = agent.convert_exit_output_to_agent_output(
                    exit_output=exit_output
                )
                return ChatHistoryResponse(
                    message_id=message_id, agent_output=agent_output
                )
            except HTTPException:
                raise
            except Exception as e:
                logger.error(f"Error retrieving chat history: {str(e)}")
                raise HTTPException(
                    status_code=500, detail=f"Error retrieving chat history: {str(e)}"
                )

        @app.get("/")
        async def root_health_check():
            return {
                "status_code": 200,
                "status": f"healthy, running: {list(self.agents.keys())}",
            }

        @app.get("/health")
        async def health_check():
            return {"status_code": 200, "status": "healthy"}

        @app.get("/sessions")
        async def list_sessions():
            """List all active agent sessions."""
            sessions = []
            for name, agent in self.agents.items():
                sessions.append({
                    "session_name": name,
                    "db_connection_uri": agent.db_connection_uri,
                    "session_db_path": agent.session_db_path if hasattr(agent, "session_db_path") else None,
                })
            return {"status": 200, "sessions": sessions}

        @app.get("/session_info", response_model=SessionInfoResponse)
        async def get_session_info(session_name: Optional[str] = None):
            try:
                agent = self._get_agent(session_name)
                s_name = getattr(agent, "session_name", None)
                db_connection_uri = getattr(agent, "db_connection_uri", None)
                session_db_path = getattr(agent, "session_db_path", None)

                if any(
                    attr is None
                    for attr in [s_name, db_connection_uri, session_db_path]
                ):
                    raise ValueError("One or more required attributes are None")

                return SessionInfoResponse(
                    status=200,
                    session_name=s_name,
                    db_connection_uri=db_connection_uri,
                    session_db_path=session_db_path,
                    base_url=f"{self.url}:{self.port}",
                    created_at=datetime.now(),
                )
            except HTTPException:
                raise
            except Exception as e:
                logger.error(f"Error getting session info: {str(e)}")
                return SessionInfoResponse(
                    status=500,
                    session_name=None,
                    db_connection_uri=None,
                    session_db_path=None,
                    base_url=None,
                    created_at=None,
                )

        return app

    def launch(self):
        import uvicorn

        logger.info(f"Starting server on port {self.port}")
        uvicorn.run(self.app, host=self.url, port=int(self.port))
