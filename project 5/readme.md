# Property Segmentation System

A Flask web application that groups properties into three segments based on price, area, rooms and location-related information using K-Means clustering.

## Features

- User registration, login and logout with password hashing
- Add, view, update, delete, search and filter properties
- K-Means clustering with feature scaling
- Cluster assignment for new properties
- Cluster statistics and scatter plot
- Dashboard with price, area and cluster distribution charts
- Keyword-based real estate help chatbot

## Input Features

- Property price
- Property area (sq ft)
- Number of bedrooms
- Number of bathrooms
- Distance from schools (km)
- Distance from public transport (km)
- Distance from market (km)

## Tech Stack

- **Backend:** Python, Flask
- **Database:** SQLite
- **Machine learning:** scikit-learn
- **Frontend:** HTML, CSS, Bootstrap, Chart.js

## Project Structure

```
├── app.py
├── db.sqlite
├── README.md
├── assets/
│   ├── dashboard.png
│   ├── chatbot.png
│   └── cluster.png
└── templates/
    ├── index.html
    ├── login.html
    ├── register.html
    ├── dashboard.html
    ├── add_property.html
    ├── view_properties.html
    ├── segmentation.html
    ├── chatbot.html
    └── about.html
```

## Installation

1. Open a terminal in the project folder.
2. Install the dependencies:
   ```bash
   pip install flask scikit-learn
   ```
3. Start the application:
   ```bash
   python app.py
   ```
4. Open `http://127.0.0.1:5000` and register an account.

An internet connection is needed to load Bootstrap and Chart.js.

## How Clustering Works

1. The seven input features are read from the database.
2. `StandardScaler` puts them on a comparable scale.
3. K-Means divides the properties into 3 clusters.
4. Clusters are numbered from lowest to highest average price.
5. A new property is scaled the same way and assigned to the nearest cluster.

## Screenshots

### Dashboard

![Dashboard](assets/dashboard.png)

### Chatbot

![Chatbot](assets/chatbot.png)

### Property Clusters

![Property Clusters](assets/cluster.png)

## Note

The sample data is synthetic. Segments are for demonstration and are not property valuations.