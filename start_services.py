#!/usr/bin/env python3
"""
Script to start both backend and frontend services
"""

import subprocess
import sys
import time
import webbrowser
from pathlib import Path

def start_backend():
    """Start the backend FastAPI server"""
    print("🚀 Starting MedGuard Backend...")
    
    backend_dir = Path("backend")
    if not backend_dir.exists():
        print("❌ Backend directory not found!")
        return None
    
    try:
        # Change to backend directory and start uvicorn
        process = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--reload"],
            cwd=backend_dir,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )
        
        print(f"✅ Backend started with PID: {process.pid}")
        return process
        
    except Exception as e:
        print(f"❌ Failed to start backend: {e}")
        return None

def start_frontend():
    """Start the frontend React development server"""
    print("🚀 Starting MedGuard Frontend...")
    
    frontend_dir = Path("frontend")
    if not frontend_dir.exists():
        print("❌ Frontend directory not found!")
        return None
    
    try:
        # Check if node_modules exists
        node_modules = frontend_dir / "node_modules"
        if not node_modules.exists():
            print("📦 Installing frontend dependencies...")
            install_process = subprocess.run(
                ["npm", "install"],
                cwd=frontend_dir,
                capture_output=True,
                text=True
            )
            if install_process.returncode != 0:
                print(f"❌ Failed to install dependencies: {install_process.stderr}")
                return None
        
        # Start npm start
        process = subprocess.Popen(
            ["npm", "start"],
            cwd=frontend_dir,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )
        
        print(f"✅ Frontend started with PID: {process.pid}")
        return process
        
    except Exception as e:
        print(f"❌ Failed to start frontend: {e}")
        return None

def check_services():
    """Check if services are running"""
    import requests
    
    # Check backend health
    try:
        response = requests.get("http://localhost:8000/api/v1/health", timeout=5)
        if response.status_code == 200:
            print("✅ Backend is healthy")
            return True
    except:
        print("❌ Backend is not responding")
        return False

def main():
    """Main function to start all services"""
    print("🎯 MedGuard Service Starter")
    print("=" * 40)
    
    # Start backend
    backend_process = start_backend()
    if not backend_process:
        print("❌ Cannot proceed without backend")
        return
    
    # Wait a bit for backend to start
    print("⏳ Waiting for backend to initialize...")
    time.sleep(3)
    
    # Start frontend
    frontend_process = start_frontend()
    if not frontend_process:
        print("⚠️  Continuing without frontend...")
    
    # Wait for services to be ready
    print("⏳ Waiting for services to be ready...")
    time.sleep(5)
    
    # Check services
    if check_services():
        print("\n🎉 Services are ready!")
        print("\n📱 Access URLs:")
        print("   • Backend API: http://localhost:8000")
        print("   • API Docs:   http://localhost:8000/docs")
        print("   • Frontend:   http://localhost:3000")
        
        # Open browser
        try:
            print("\n🌐 Opening browser...")
            webbrowser.open("http://localhost:3000")
        except:
            print("⚠️  Could not open browser automatically")
        
        print("\n⌨️  Press Ctrl+C to stop all services")
        
        try:
            # Keep running until interrupted
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            print("\n🛑 Stopping services...")
            
            if backend_process:
                backend_process.terminate()
                print("✅ Backend stopped")
            
            if frontend_process:
                frontend_process.terminate()
                print("✅ Frontend stopped")
            
            print("👋 Goodbye!")
    else:
        print("❌ Services failed to start properly")
        
        if backend_process:
            backend_process.terminate()
        if frontend_process:
            frontend_process.terminate()

if __name__ == "__main__":
    main()
