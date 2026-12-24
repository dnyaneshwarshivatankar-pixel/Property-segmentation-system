"""Property Segmentation System. Run: pip install flask scikit-learn && python app.py"""
import math, os, random, secrets, sqlite3
from functools import wraps
from flask import Flask, abort, flash, g, jsonify, redirect, render_template, request, session, url_for
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from werkzeug.security import check_password_hash, generate_password_hash

DB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "db.sqlite")
app = Flask(__name__)
app.config.update(SECRET_KEY=os.environ.get("SECRET_KEY") or secrets.token_hex(32), SESSION_COOKIE_SAMESITE="Lax")
# key, label, type, maximum
FIELDS = [("price", "Price", float, 1000000000), ("area", "Area (sq ft)", float, 100000),
          ("bedrooms", "Bedrooms", int, 50), ("bathrooms", "Bathrooms", float, 50),
          ("school_km", "Distance to school (km)", float, 500), ("transport_km", "Distance to transport (km)", float, 500),
          ("market_km", "Distance to market (km)", float, 500)]
KEYS = [f[0] for f in FIELDS]

INSERT = f"INSERT INTO properties(name,{','.join(KEYS)}) VALUES({','.join('?' * (len(KEYS) + 1))})"

def db():
    if "db" not in g:
        g.db = sqlite3.connect(DB)
        g.db.row_factory = sqlite3.Row
    return g.db

@app.teardown_appcontext
def close_db(_):
    if "db" in g:
        g.pop("db").close()

def init_db():
    con = sqlite3.connect(DB)
    con.executescript("""
    CREATE TABLE IF NOT EXISTS users(id INTEGER PRIMARY KEY, username TEXT UNIQUE NOT NULL, password TEXT NOT NULL);
    CREATE TABLE IF NOT EXISTS properties(id INTEGER PRIMARY KEY, name TEXT NOT NULL, price REAL NOT NULL, area REAL NOT NULL,
        bedrooms INTEGER NOT NULL, bathrooms REAL NOT NULL, school_km REAL NOT NULL, transport_km REAL NOT NULL,
        market_km REAL NOT NULL);""")
    if not con.execute("SELECT 1 FROM properties").fetchone():
        r = random.Random(42)
        # price, area, bedrooms, bathrooms, then a shared distance range in km
        groups = [((60000, 140000), (450, 900), (1, 2), (1, 1), (2, 6)),
                  ((160000, 320000), (1000, 1800), (2, 3), (2, 2), (1, 4)),
                  ((420000, 900000), (2200, 4500), (4, 6), (3, 5), (0, 2))]
        for i in range(60):
            price, area, beds, baths, (near, far) = groups[i % 3]
            values = [f"Sample Property {i+1:02}"] + [r.randint(*x) for x in (price, area, beds, baths)]
            values += [round(r.uniform(near + .2, far + .5), 1) for _ in range(3)]
            con.execute(INSERT, values)
    con.commit()
    con.close()

def analyse(new=None):
    """Cluster all properties. Return (rows, statistics, predicted cluster of `new`)."""
    rows = [dict(r, cluster=None) for r in db().execute("SELECT * FROM properties ORDER BY id")]
    X = [[r[k] for k in KEYS] for r in rows]
    if len({tuple(x) for x in X}) < 3:
        return rows, [], None
    scaler = StandardScaler()
    model = KMeans(n_clusters=3, n_init=10, random_state=42)
    labels = model.fit_predict(scaler.fit_transform(X))
    mean = lambda items, k: sum(i[k] for i in items) / len(items)
    # Number clusters from lowest to highest average price.
    order = sorted(range(3), key=lambda c: mean([r for r, l in zip(rows, labels) if l == c], "price"))
    for r, l in zip(rows, labels):
        r["cluster"] = order.index(l) + 1
    stats = []
    for n in (1, 2, 3):
        members = [r for r in rows if r["cluster"] == n]
        s = {"cluster": n, "count": len(members), "traits": []}
        for k, label, *_ in FIELDS:
            s[k] = mean(members, k)
            overall = mean(rows, k)
            word = "Higher" if s[k] > overall * 1.15 else "Lower" if s[k] < overall * .85 else "Near-average"
            s["traits"].append(f"{word} {label.lower()}")
        stats.append(s)
    predicted = None
    if new:
        predicted = order.index(model.predict(scaler.transform([[new[k] for k in KEYS]]))[0]) + 1
    return rows, stats, predicted

def validate(form, need_name=True):
    data, errors = {"name": form.get("name", "").strip()}, []
    if need_name and not 1 <= len(data["name"]) <= 80:
        errors.append("Enter a name of up to 80 characters.")
    for key, label, cast, high in FIELDS:
        data[key] = form.get(key, "").strip()
        try:
            value = cast(data[key])
            if not (math.isfinite(value) and 0 <= value <= high):
                raise ValueError
            data[key] = value
            if key in ("price", "area") and value == 0:
                errors.append(f"{label} must be above 0.")
        except (ValueError, OverflowError):
            kind = "a whole number" if cast is int else "a number"
            errors.append(f"{label} must be {kind} from 0 to {high:,}.")
    return data, errors

def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if "user" not in session:
            flash("Log in to continue.", "warning")
            return redirect(url_for("login"))
        return view(*args, **kwargs)
    return wrapped

@app.before_request
def csrf_protect():
    session.setdefault("csrf", secrets.token_hex(16))
    if request.method == "POST":
        sent = request.form.get("csrf") or request.headers.get("X-CSRF-Token", "")
        if not secrets.compare_digest(sent.encode(), session["csrf"].encode()):
            abort(400, "Your form expired. Reload the page and try again.")

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/about")
def about():
    return render_template("about.html")

@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        name = request.form.get("username", "").strip().lower()
        pw = request.form.get("password", "")
        if not 3 <= len(name) <= 30 or not name.replace("_", "").isalnum():
            flash("Username must be 3–30 letters, numbers or underscores.", "danger")
        elif len(pw) < 8 or pw != request.form.get("confirm"):
            flash("Passwords must match and have at least 8 characters.", "danger")
        else:
            try:
                db().execute("INSERT INTO users(username,password) VALUES(?,?)", (name, generate_password_hash(pw)))
                db().commit()
                flash("Account created. You can log in now.", "success")
                return redirect(url_for("login"))
            except sqlite3.IntegrityError:
                flash("That username is taken.", "danger")
    return render_template("register.html")

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        name = request.form.get("username", "").strip().lower()
        user = db().execute("SELECT * FROM users WHERE username=?", (name,)).fetchone()
        if user and check_password_hash(user["password"], request.form.get("password", "")):
            session.clear()
            session["user"] = user["username"]
            return redirect(url_for("dashboard"))
        flash("Incorrect username or password.", "danger")
    return render_template("login.html")

@app.route("/logout", methods=["POST"])
def logout():
    session.clear()
    flash("You have logged out.", "success")
    return redirect(url_for("index"))

@app.route("/dashboard")
@login_required
def dashboard():
    rows, stats, _ = analyse()
    totals = {k: sum(r[k] for r in rows) for k in KEYS}
    return render_template("dashboard.html", total=len(rows), totals=totals, areas=[r["area"] for r in rows], stats=stats, fields=FIELDS)

@app.route("/segmentation", methods=["GET", "POST"])
@login_required
def segmentation():
    new, errors = validate(request.form, False) if request.method == "POST" else (None, [])
    for e in errors:
        flash(e, "danger")
    rows, stats, predicted = analyse(None if errors else new)
    return render_template("segmentation.html", properties=rows, stats=stats, predicted=predicted,
                           new=new or {}, fields=FIELDS)

@app.route("/properties/add", methods=["GET", "POST"])
@app.route("/properties/<int:cid>/edit", methods=["GET", "POST"])
@login_required
def add_property(cid=None):
    property = {}
    if cid is not None:
        property = db().execute("SELECT * FROM properties WHERE id=?", (cid,)).fetchone() or abort(404)
    if request.method == "POST":
        property, errors = validate(request.form)
        if not errors:
            values = [property["name"]] + [property[k] for k in KEYS]
            if cid is None:
                db().execute(INSERT, values)
            else:
                db().execute(f"UPDATE properties SET name=?,{','.join(k + '=?' for k in KEYS)} WHERE id=?", values + [cid])
            db().commit()
            flash("Property saved.", "success")
            return redirect(url_for("view_properties"))
        for e in errors:
            flash(e, "danger")
    return render_template("add_property.html", c=property, editing=cid is not None, fields=FIELDS)

@app.route("/properties")
@login_required
def view_properties():
    rows = analyse()[0]
    q = request.args.get("q", "").strip().lower()
    if q:
        rows = [r for r in rows if q in r["name"].lower() or q == str(r["id"])]
    for key in KEYS:
        low = request.args.get("min_" + key, type=float)
        high = request.args.get("max_" + key, type=float)
        rows = [r for r in rows if (low is None or r[key] >= low) and (high is None or r[key] <= high)]
    cluster = request.args.get("cluster", type=int)
    if cluster:
        rows = [r for r in rows if r["cluster"] == cluster]
    return render_template("view_properties.html", properties=rows, fields=FIELDS)

@app.route("/properties/<int:cid>/delete", methods=["POST"])
@login_required
def delete_property(cid):
    if not db().execute("DELETE FROM properties WHERE id=?", (cid,)).rowcount:
        abort(404)
    db().commit()
    flash("Property deleted.", "success")
    return redirect(url_for("view_properties"))

ANSWERS = [
    (("add", "new property"), "Open Add property, fill in the name and seven values, then save."),
    (("edit", "update", "delete", "search", "filter", "record"), "Open Properties to search, filter, edit or delete records."),
    (("assign", "predict"), "On Segmentation, enter seven values under Assign a cluster. This does not save the property."),
    (("cluster", "segment", "k-means", "kmeans"),
     "K-Means groups similar properties into 3 clusters, numbered from lowest to highest average price. The Segmentation page lists each cluster's averages and traits."),
    (("price", "area", "bedroom", "bathroom", "distance", "school", "transport", "market", "feature"),
     "Clustering uses price, area, bedrooms, bathrooms and distances to schools, transport and market, all scaled."),
    (("chart", "dashboard", "statistic"), "The Dashboard has totals and charts. Segmentation has a scatter plot."),
    (("login", "register", "password", "logout", "account"), "Register, then log in. Logout is in the top menu."),
    (("hello", "hi", "hey"), "Hello. Ask me about property clusters or finding a page."),
]

@app.route("/chatbot", methods=["GET", "POST"])
def chatbot():
    if request.method == "GET":
        return render_template("chatbot.html")
    data = request.get_json(silent=True)
    text = str(data.get("message", "") if isinstance(data, dict) else "")[:300].lower()
    words = " " + "".join(c if c.isalnum() or c == "-" else " " for c in text) + " "
    reply = next((a for keys, a in ANSWERS
                  if any((f" {k} " if len(k) < 4 else f" {k}") in words for k in keys)),
                 "I can help with property clusters, records and navigation.")
    return jsonify(reply=reply)

@app.errorhandler(400)
@app.errorhandler(404)
@app.errorhandler(405)
@app.errorhandler(500)
def error_page(e):
    return render_template("index.html", error=e), e.code

init_db()

if __name__ == "__main__":
    app.run(debug=os.environ.get("FLASK_DEBUG") == "1")