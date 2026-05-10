import os
import google.generativeai as genai

# Tắt cảnh báo thư viện
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

def setup_gemini_auth(key_file="gg-key.json"):
    """Sử dụng lại logic xác thực REST đã fix tường lửa của chúng ta"""
    print("Đang thiết lập xác thực...")
    genai.configure(transport="rest")
    
    api_key = os.getenv("GOOGLE_API_KEY")
    if api_key:
        genai.configure(api_key=api_key, transport="rest")
        return True
        
    if os.path.exists(key_file):
        os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = os.path.abspath(key_file)
        return True
        
    return False

def main():
    print("="*60)
    print("CÔNG CỤ KIỂM TRA DANH SÁCH MODEL GEMINI HỢP LỆ")
    print("="*60)
    
    if not setup_gemini_auth():
        print("Lỗi: Không tìm thấy phương thức xác thực.")
        return

    print("Đang kết nối tới máy chủ Google để lấy danh sách...")
    
    try:
        models = genai.list_models()
        count = 0
        print("\nmodel name:")
        
        for m in models:
            # Chỉ lấy các model có hỗ trợ hàm generateContent mà chúng ta đang dùng
            if 'generateContent' in m.supported_generation_methods:
                print(f"Tên khai báo: {m.name}")
                count += 1
                
        print("-" * 50)
        print(f"Tìm thấy tổng cộng {count} model phù hợp.")
        print("Vui lòng copy tên model bạn thấy (ví dụ: models/gemini-1.5-pro-latest) và gửi cho tôi nhé!")
        
    except Exception as e:
        print(f"Lỗi khi lấy danh sách model: {e}")

if __name__ == "__main__":
    main()