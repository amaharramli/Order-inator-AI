# 🧾 Order-inator AI — Restoran hesablarını ədalətli bölüşdürən süni intellekt agenti

**Order-inator AI** — restoran çekinin şəklini analiz edən, təamları dostlar arasında rahat bölüşdürən, heç bir porsiyanın unudulmadığını alətlər (Function Calling) vasitəsilə yoxlayan və yekun hesabı servis haqqı daxil olmaqla birbaşa Telegram çatına göndərən Telegram Mini App və süni intellekt agentidir.

- **Telegram bot:** [@order_inator_agent_bot](https://t.me/order_inator_agent_bot)
- **Veb tətbiq:** [order-inator.vercel.app](https://order-inator.vercel.app)

---

## 🎯 Həll etdiyi real problem və dəyəri

Dostlarla və ya həmkarlarla restoranda yemək yedikdən sonra uzun çeki bölmək həmişə vaxt aparır: kimsə tək yemək sifariş edir, bəzi təamlar bir neçə nəfər arasında paylaşılır, sonda isə ümumi məbləğin üzərinə servis haqqı və ya ƏDV (10–15%) əlavə olunur. Kalkulyatorla əl ilə hesabladıqda səhv etmək çox asandır.

**Order-inator AI** bu problemi birbaşa Telegram daxilində 15 saniyəyə həll edir:
- Əlavə tətbiq yükləməyə və qeydiyyatdan keçməyə ehtiyac yoxdur.
- Çeki kamera ilə çəkmək və ya qalereyadan yükləmək kifayətdir — süni intellekt bütün təamları, porsiyaları, valyutanı (göstərilməyibsə avtomatik **AZN**) və servis faizini oxuyur.
- Hər təamın altında bir toxunuşla iştirakçı adlarını və ya **«Hamı»** düyməsini seçmək mümkündür.

---

## 🏗️ Arxitektura və agentin iş sxemi

```mermaid
flowchart TD
    A[İstifadəçi: Telegram Mini App və ya Bot çatı] -->|Çekin şəkli| B[FastAPI Backend on Vercel]
    B -->|Gemini Vision + Structured Output| C[Təamların, porsiyaların, valyutanın və servis %-nin çıxarılması]
    C --> D[Hər təam üçün iştirakçıların seçilməsi]
    D -->|Bölgü məlumatları JSON| E[Gemini Agent: System Prompt + Tools]
    E -->|Addım 1: Alət çağırışı| F{audit_portions}
    F -->|Adı seçilməmiş təam və ya porsiya var| G[Hesablamanın dayandırılması və xəbərdarlıq]
    G --> D
    F -->|100% porsiya bölüşdürülüb| H[Addım 2: calculate_final_split]
    H --> I[Servis haqqı və yuvarlaqlaşdırma daxil yekun hesab]
    I -->|Telegram Bot API| J[Nəticənin Telegram çatına göndərilməsi]
