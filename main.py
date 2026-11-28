import os
import asyncio
from fastapi import FastAPI
from telegram import Update
from telegram.ext import ApplicationBuilder, CommandHandler, ContextTypes
from dotenv import load_dotenv

load_dotenv()

# FastAPI setup
app = FastAPI()

@app.get("/")
async def root():
    return {"message": "Order-inator API is running"}

# AI Agent Tools
def get_menu():
    return "Menu: Pizza, Pasta, Salad"

def place_order(item: str):
    return f"Order placed for {item}"

def check_status(order_id: str):
    return f"Order {order_id} is being prepared"

# AI Agent Logic (Mock)
async def ai_agent(query: str):
    # This is a placeholder for real AI logic with tool calling
    if "menu" in query.lower():
        return get_menu()
    elif "order" in query.lower():
        return place_order("Pizza")
    elif "status" in query.lower():
        return check_status("123")
    return "I can help you with the menu, placing orders, or checking status."

# Telegram Bot handlers
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text("Welcome to Order-inator! How can I help you today?")

async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    response = await ai_agent(update.message.text)
    await update.message.reply_text(response)

# Run both FastAPI and Telegram Bot
async def run_bot():
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    if not token:
        print("TELEGRAM_BOT_TOKEN not found in .env")
        return
    
    application = ApplicationBuilder().token(token).build()
    application.add_handler(CommandHandler("start", start))
    # In a real app, you'd add a MessageHandler for all text
    
    await application.initialize()
    await application.start()
    await application.updater.start_polling()

@app.on_event("startup")
async def startup_event():
    asyncio.create_task(run_bot())

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
