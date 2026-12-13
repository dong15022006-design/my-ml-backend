from fastapi import FastAPI, HTTPException
import pybreaker
import asyncpg
import os
import httpx
from pydantic import BaseModel
from dotenv import load_dotenv
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi import Request
from fastapi.responses import HTMLResponse
from supabase import create_client, Client
from fastapi import Depends, Header
from typing import Optional
from fastapi.security import HTTPBearer
from fastapi.openapi.utils import get_openapi

# Load biến môi trường từ file .env
load_dotenv()

# Khởi tạo app với cấu hình giữ token khi tải lại trang
app = FastAPI(
    title="He thong API ML - Chong sap Module",
    swagger_ui_parameters={"persistAuthorization": True}
)

# Hàm custom_openapi để thêm nút Authorize vào Swagger
def custom_openapi():
    if app.openapi_schema:
        return app.openapi_schema
    openapi_schema = get_openapi(
        title="He thong API ML - Chong sap Module",
        version="0.1.0",
        description="API cho hệ thống AI",
        routes=app.routes,
    )
    openapi_schema["components"]["securitySchemes"] = {
        "BearerAuth": {
            "type": "http",
            "scheme": "bearer",
            "bearerFormat": "JWT",
        }
    }
    for path in openapi_schema["paths"].values():
        for method in path.values():
            method["security"] = [{"BearerAuth": []}]
            
    app.openapi_schema = openapi_schema
    return app.openapi_schema

app.openapi = custom_openapi

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
app.mount("/static", StaticFiles(directory=os.path.join(BASE_DIR, "static")), name="static")
templates = Jinja2Templates(directory=os.path.join(BASE_DIR, "templates"))

# Lấy thông tin Database
DATABASE_URL = os.getenv("DATABASE_URL")

# --- CẤU HÌNH SUPABASE AUTH ---
SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_SECRET_KEY = os.getenv("SUPABASE_SECRET_KEY")

if not SUPABASE_URL or not SUPABASE_SECRET_KEY:
    print("CẢNH BÁO: Thiếu SUPABASE_URL hoặc SUPABASE_SECRET_KEY trong file .env")

supabase: Client = create_client(SUPABASE_URL, SUPABASE_SECRET_KEY)

# --- LẤY URL CỦA 4 DỰ ÁN CON TỪ BIẾN MÔI TRƯỜNG ---
# (Mặc định là localhost nếu chưa có biến môi trường)
DA1_URL = os.getenv("DA1_URL", "http://127.0.0.1:8001")
DA2_URL = os.getenv("DA2_URL", "http://127.0.0.1:8002")
DA3_URL = os.getenv("DA3_URL", "http://127.0.0.1:8003")
DA4_URL = os.getenv("DA4_URL", "http://127.0.0.1:8004")

# Hàm kiểm tra token hợp lệ
async def verify_token(authorization: Optional[str] = Header(None)):
    if not authorization:
        raise HTTPException(status_code=401, detail="Chưa đăng nhập. Vui lòng đăng nhập để tiếp tục.")
    
    if not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Token không hợp lệ.")
    
    token = authorization.split(" ")[1]
    
    try:
        user = supabase.auth.get_user(token)
        if not user:
            raise HTTPException(status_code=401, detail="Token đã hết hạn hoặc không hợp lệ.")
        return user
    except Exception as e:
        raise HTTPException(status_code=401, detail=f"Lỗi xác thực: {str(e)}")

# --- CẤU HÌNH CIRCUIT BREAKER ---
breaker_da1 = pybreaker.CircuitBreaker(fail_max=3, reset_timeout=30)
breaker_da2 = pybreaker.CircuitBreaker(fail_max=3, reset_timeout=30)
breaker_da3 = pybreaker.CircuitBreaker(fail_max=3, reset_timeout=30)
breaker_da4 = pybreaker.CircuitBreaker(fail_max=3, reset_timeout=30)

async def get_db_connection():
    return await asyncpg.connect(DATABASE_URL)

# --- ĐỊNH NGHĨA DỮ LIỆU ĐẦU VÀO ---
class IrisInput(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float

class CancerInput(BaseModel):
    mean_radius: float
    mean_texture: float
    mean_perimeter: float
    mean_area: float
    mean_smoothness: float
    mean_compactness: float
    mean_concavity: float
    mean_concave_points: float
    mean_symmetry: float
    mean_fractal_dimension: float
    radius_error: float
    texture_error: float
    perimeter_error: float
    area_error: float
    smoothness_error: float
    compactness_error: float
    concavity_error: float
    concave_points_error: float
    symmetry_error: float
    fractal_dimension_error: float
    worst_radius: float
    worst_texture: float
    worst_perimeter: float
    worst_area: float
    worst_smoothness: float
    worst_compactness: float
    worst_concavity: float
    worst_concave_points: float
    worst_symmetry: float
    worst_fractal_dimension: float

# --- API CHO DỰ ÁN DA1 ---
@app.post("/api/da1/predict")
async def predict_da1(data: IrisInput, user: dict = Depends(verify_token)):
    try:
        @breaker_da1
        async def run_model():
            async with httpx.AsyncClient() as client:
                response = await client.post(
                    f"{DA1_URL}/api/predict", 
                    json=data.model_dump()
                )
                response.raise_for_status()
                return response.json()
        
        result = await run_model()
        return {"status": "success", "module": "DA1", "data": result}
    except pybreaker.CircuitBreakerError:
        raise HTTPException(status_code=503, detail="Module DA1 đang bảo trì (Circuit Breaker Open)")
    except httpx.RequestError:
        raise HTTPException(status_code=500, detail="Không thể kết nối đến Dự án 1")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# --- API CHO DỰ ÁN DA2 ---
@app.post("/api/da2/predict")
async def predict_da2(data: CancerInput, user: dict = Depends(verify_token)):
    try:
        @breaker_da2
        async def run_model():
            async with httpx.AsyncClient() as client:
                response = await client.post(
                    f"{DA2_URL}/api/predict", 
                    json=data.model_dump()
                )
                response.raise_for_status()
                return response.json()
        
        result = await run_model()
        return {"status": "success", "module": "DA2", "data": result}
    except pybreaker.CircuitBreakerError:
        raise HTTPException(status_code=503, detail="Module DA2 đang bảo trì")
    except httpx.RequestError:
        raise HTTPException(status_code=500, detail="Không thể kết nối đến Dự án 2")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# --- API CHO DỰ ÁN DA3 ---
@app.get("/api/da3/forecast")
async def forecast_da3(user: dict = Depends(verify_token)):
    try:
        @breaker_da3
        async def run_model():
            async with httpx.AsyncClient() as client:
                response = await client.get(f"{DA3_URL}/api/v1/forecast")
                response.raise_for_status()
                return response.json()
        
        result = await run_model()
        return {"status": "success", "module": "DA3", "data": result}
    except pybreaker.CircuitBreakerError:
        raise HTTPException(status_code=503, detail="Module DA3 đang bảo trì")
    except httpx.RequestError:
        raise HTTPException(status_code=500, detail="Không thể kết nối đến Dự án 3")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# --- API CHO DỰ ÁN DA4 ---
@app.get("/api/da4/recommend/{movie_id}")
async def recommend_da4(movie_id: int, top_n: int = 5, user: dict = Depends(verify_token)):
    try:
        @breaker_da4
        async def run_model():
            async with httpx.AsyncClient() as client:
                response = await client.get(
                    f"{DA4_URL}/api/recommend/{movie_id}?top_n={top_n}"
                )
                response.raise_for_status()
                return response.json()
        
        result = await run_model()
        return {"status": "success", "module": "DA4", "data": result}
    except pybreaker.CircuitBreakerError:
        raise HTTPException(status_code=503, detail="Module DA4 đang bảo trì")
    except httpx.RequestError:
        raise HTTPException(status_code=500, detail="Không thể kết nối đến Dự án 4")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# --- ROUTE GIAO DIỆN WEB PORTAL ---
@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")

@app.get("/project/{project_id}", response_class=HTMLResponse)
async def project_page(request: Request, project_id: str):
    return templates.TemplateResponse(
        request=request, 
        name="project.html", 
        context={"project_id": project_id}
    )

# ==========================================
# API ĐĂNG NHẬP (SSO) & ROUTE GIAO DIỆN
# ==========================================
class LoginRequest(BaseModel):
    email: str
    password: str

@app.post("/api/login")
async def api_login(request: LoginRequest):
    try:
        response = supabase.auth.sign_in_with_password({
            "email": request.email,
            "password": request.password
        })
        return {
            "status": "success",
            "message": "Đăng nhập thành công",
            "access_token": response.session.access_token,
            "user": response.user.email
        }
    except Exception as e:
        raise HTTPException(status_code=401, detail="Sai email hoặc mật khẩu!")

@app.get("/login", response_class=HTMLResponse)
async def login_page(request: Request):
    return templates.TemplateResponse(request=request, name="login.html")

@app.post("/api/register")
async def api_register(request: LoginRequest):
    try:
        response = supabase.auth.sign_up({
            "email": request.email,
            "password": request.password
        })
        return {
            "status": "success",
            "message": "Đăng ký thành công",
            "user": response.user.email
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/register", response_class=HTMLResponse)
async def register_page(request: Request):
    return templates.TemplateResponse(request=request, name="register.html")