# 📋 Intelligent Attendance Network - User Manual

> **Face Recognition-Powered Attendance Tracking System**

---

## 📑 Table of Contents

1. [Installation Guide](#-installation-guide)
2. [Overview](#-overview)
3. [Getting Started](#-getting-started)
4. [Features](#-features)
5. [Step-by-Step Guide](#-step-by-step-guide)
6. [Understanding the Interface](#-understanding-the-interface)
7. [Downloading Attendance Logs](#-downloading-attendance-logs)
8. [Troubleshooting](#-troubleshooting)
9. [FAQ](#-faq)

---

## 💻 Installation Guide


### Step 1: Install uv

**uv** is a fast Python package manager. It is the package manager used in this project. Install it first:

#### Windows (PowerShell)
```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

#### macOS / Linux
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Verify installation:
```bash
uv --version
```

---

### Step 2: Clone or Download the Project

```bash
# Option A: Clone with Git
git clone <repository-url>
cd "Model working"

# Option B: Download ZIP and extract, then navigate to folder
cd "C:\path\to\Model working"
```

---

### Step 3: Install Dependencies

Run this single command to create the virtual environment and install all packages:

```bash
uv sync
```

This automatically:
- ✅ Creates a `.venv` virtual environment
- ✅ Installs Python 3.10+ if needed
- ✅ Installs all required packages from `pyproject.toml`

**Installed packages:**
| Package | Purpose |
|---------|---------|
| `streamlit` | Web interface framework |
| `numpy` | Numerical computations |
| `opencv-python` | Camera capture & image processing |
| `ultralytics` | YOLOv8 face detection |
| `deepface` | ArcFace face recognition |
| `tf-keras` | Deep learning backend |
| `pandas` | Data handling & CSV export |

---

### Step 4: Download YOLO Face Model

The app requires the YOLOv8 face detection model. Make sure the following file is in your project folder:

```
yolov8s-face-lindevs.pt
```

If missing, download from the [lindevs/yolov8-face](https://github.com/lindevs/yolov8-face) repository.


### Step 5: Launch the Application

```bash
uv run streamlit run attendance_app.py
```

The app will open in your browser at `http://localhost:8501`

---

## 🎯 Overview

The **Intelligent Attendance Network** is an automated attendance tracking system that uses advanced face recognition technology (YOLOv8 + ArcFace) to identify individuals and log their check-in and check-out times.

### Key Benefits
- ✅ **Automated** - No manual roll calls needed
- ✅ **Fast** - Instantly recognizes faces in real-time
- ✅ **Accurate** - Uses state-of-the-art AI models
- ✅ **Exportable** - Download logs as CSV files
- ✅ **No Duplicates** - Each person is logged only once per session

---

## 🚀 Getting Started

### Prerequisites
1. A working webcam connected to your computer
2. The face gallery file (`gallery_arcface.npz`) with enrolled faces
3. Dependencies installed via `uv sync`

### Launching the Application

1. Open a terminal in the project folder
2. Run the following command:
   ```bash
   uv run streamlit run attendance_app.py
   ```
3. The app will open in your default web browser at `http://localhost:8501`

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| 🟢 **CHECK IN Mode** | Log people as "IN" when they arrive |
| 🔴 **CHECK OUT Mode** | Log people as "OUT" when they leave |
| 📅 **Event Name** | Tag all entries with a specific event name |
| 📹 **Live Camera Feed** | Real-time video with face detection overlays |
| 📊 **Statistics** | Live count of check-ins and check-outs |
| 📋 **Log Preview** | View all attendance records in a table |
| 💾 **CSV Download** | Export attendance data for external use |
| 🗑️ **Clear Logs** | Reset all attendance data for a new session |

---

## 📖 Step-by-Step Guide

### Step 1: Set Up Your Event

1. Look at the **sidebar** on the right side of the screen
2. Find the **"Event Details"** section
3. Enter your event name (e.g., "Team Meeting", "Workshop Day 1", "Conference")

> 💡 **Tip:** The event name will be included in all log entries and the exported CSV filename

---

### Step 2: Start Checking People In

1. Toggle the **🟢 CHECK IN** switch to ON
2. The camera will automatically turn on
3. The status badge will show **"📥 CHECK IN MODE"**
4. Ask attendees to face the camera one at a time

When a face is recognized:
- A **green box** appears around their face
- Their name and confidence score are displayed
- A **"✓ IN"** marker appears once they're logged
- Their entry is automatically added to the attendance log

> ⚠️ **Note:** Each person can only be logged once in CHECK IN mode. If they've already been logged, they won't be logged again.

---

### Step 3: Track Check-Outs (When the Event Ends)

1. Toggle **OFF** the CHECK IN switch
2. Toggle the **🔴 CHECK OUT** switch to ON
3. The status badge will show **"📤 CHECK OUT MODE"**
4. As people leave, have them face the camera

When a face is recognized:
- An **orange box** appears around their face
- Their name and confidence score are displayed
- A **"✓ OUT"** marker appears once they're logged
- Their exit is automatically added to the attendance log

---

### Step 4: Stop Tracking

To stop the camera and pause attendance tracking:
1. Toggle **OFF** both the CHECK IN and CHECK OUT switches
2. The camera will turn off automatically
3. The status badge will show **"⏸️ IDLE"**

---

## 🖥️ Understanding the Interface

### Main Screen Layout

```
┌─────────────────────────────────────────────────────────────┐
│                    📋 Header Banner                         │
├───────────────────────────────────┬─────────────────────────┤
│                                   │  ⚙️ Controls            │
│                                   │  ├── 📅 Event Name      │
│       📹 Live Camera Feed         │  ├── 🟢 CHECK IN        │
│                                   │  ├── 🔴 CHECK OUT       │
│                                   │  ├── 📊 Statistics      │
│                                   │  └── 🗑️ Clear Logs      │
├───────────────────────────────────┴─────────────────────────┤
│                    📋 Attendance Log                        │
│  ┌─────────────────────────────────────────────────────┐   │
│  │  Name  │ Status │ Timestamp  │ Event │ Confidence   │   │
│  ├────────┼────────┼────────────┼───────┼──────────────┤   │
│  │  John  │   IN   │ 2025-01-29 │ Meet  │    0.85      │   │
│  │  Jane  │   IN   │ 2025-01-29 │ Meet  │    0.92      │   │
│  └─────────────────────────────────────────────────────┘   │
│                                                             │
│                    💾 Download CSV Button                   │
└─────────────────────────────────────────────────────────────┘
```

### Face Detection Box Colors

| Color | Meaning |
|-------|---------|
| 🟩 **Green** | Recognized person in CHECK IN mode |
| 🟧 **Orange** | Recognized person in CHECK OUT mode |
| 🟥 **Red** | Unknown person (not in the gallery) |

### Statistics Panel

The statistics panel shows:
- **Checked In** - Number of unique people who have checked in
- **Checked Out** - Number of unique people who have checked out

---

## 💾 Downloading Attendance Logs

### How to Download

1. Scroll down to the **"📋 Attendance Log"** section
2. Review the data in the preview table
3. Click the **"📥 Download CSV"** button
4. The file will be saved to your downloads folder

### CSV File Format

The downloaded CSV file contains the following columns:

| Column | Description | Example |
|--------|-------------|---------|
| Name | Person's name from the gallery | "John Doe" |
| Status | Check-in or check-out | "IN" or "OUT" |
| Timestamp | Date and time of the log | "2025-01-29 09:30:45" |
| Event | Event name you entered | "Team Meeting" |
| Confidence | Recognition confidence score | "0.85" |

### File Naming

Files are automatically named using this pattern:
```
{event_name}_{date}_{time}.csv
```

Example: `team_meeting_20250129_093045.csv`

---

## 🔧 Troubleshooting

### Camera Not Working

| Problem | Solution |
|---------|----------|
| "Camera open failed" error | Close other apps using the camera (Zoom, Teams, etc.) |
| Black screen | Check if your webcam is connected properly |
| Slow/laggy video | Close unnecessary browser tabs and applications |

### Face Not Being Recognized

| Problem | Solution |
|---------|----------|
| Red box appears | Person is not enrolled in the gallery |
| Wrong name detected | Lighting may be poor, or person needs to be re-enrolled |
| No box appears | Face is too far from camera, move closer |

### Duplicate Entries

This should not happen! The system automatically prevents duplicates:
- A person can only be logged **once** as "IN" per session
- A person can only be logged **once** as "OUT" per session
- To allow re-logging, click **"🗑️ Clear All Logs"**
---

## ❓ FAQ

### Q: Can the same person check in and check out?
**A:** Yes! A person can be logged once as "IN" and once as "OUT" in the same session. However, they cannot be logged twice with the same status.

### Q: What if I need to start fresh?
**A:** Click the **"🗑️ Clear All Logs"** button in the sidebar. This will clear all attendance records and allow everyone to be logged again.

### Q: Can I edit the attendance records?
**A:** The app doesn't support direct editing. However, you can download the CSV and edit it in Excel or Google Sheets.

---

*Last Updated: January 2025*
*Version: 1.0*
