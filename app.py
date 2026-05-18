from flask import Flask, render_template, redirect, url_for, session, request, jsonify, flash, abort
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash
from functools import wraps
from datetime import datetime
import random, string, os
import joblib
import pandas as pd

app = Flask(__name__)
app.secret_key = 'arsitek-kopi-secret-2024'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///arsitek_kopi.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

db = SQLAlchemy(app)

# ── LOAD MODEL ML ────────────────────────────────────────────────────────────
# Letakkan file .pkl di folder yang sama dengan app.py ini

try:
    kmeans_model = joblib.load('kmeans_model.pkl')
    scaler       = joblib.load('scaler.pkl')
    label_map    = joblib.load('label_map.pkl')
    print("✅ Model ML berhasil di-load!")
except Exception as e:
    kmeans_model = None
    scaler       = None
    label_map    = None
    print(f"⚠️  Model ML tidak ditemukan: {e}")

# ── MODELS ──────────────────────────────────────────────────────────────────

class User(db.Model):
    id            = db.Column(db.Integer, primary_key=True)
    name          = db.Column(db.String(100), nullable=False)
    email         = db.Column(db.String(100), unique=True, nullable=False)
    password_hash = db.Column(db.String(200), nullable=False)
    role          = db.Column(db.String(20), default='customer')
    created_at    = db.Column(db.DateTime, default=datetime.utcnow)

class Product(db.Model):
    id           = db.Column(db.Integer, primary_key=True)
    name         = db.Column(db.String(100), nullable=False)
    category     = db.Column(db.String(50),  nullable=False)
    price        = db.Column(db.Integer,     nullable=False)
    description  = db.Column(db.Text)
    image_front  = db.Column(db.String(200))
    image_back   = db.Column(db.String(200))
    is_available = db.Column(db.Boolean, default=True)

class Order(db.Model):
    id               = db.Column(db.Integer, primary_key=True)
    # ✅ BARU: user_id untuk menghubungkan order dengan customer
    user_id          = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=True)
    order_code       = db.Column(db.String(20), unique=True, nullable=False)
    delivery_type    = db.Column(db.String(20), default='pickup')
    delivery_address = db.Column(db.String(300))
    payment_method   = db.Column(db.String(20), default='cash')
    status           = db.Column(db.String(20), default='pending')
    subtotal         = db.Column(db.Integer, default=0)
    service_fee      = db.Column(db.Integer, default=5000)
    tax              = db.Column(db.Integer, default=0)
    total            = db.Column(db.Integer, default=0)
    created_at       = db.Column(db.DateTime, default=datetime.utcnow)
    items            = db.relationship('OrderItem', backref='order', lazy=True)

class OrderItem(db.Model):
    id           = db.Column(db.Integer, primary_key=True)
    order_id     = db.Column(db.Integer, db.ForeignKey('order.id'), nullable=False)
    product_id   = db.Column(db.Integer, db.ForeignKey('product.id'))
    product_name = db.Column(db.String(100), nullable=False)
    price        = db.Column(db.Integer,     nullable=False)
    quantity     = db.Column(db.Integer, default=1)
    options      = db.Column(db.String(200))

# ── ML HELPER ────────────────────────────────────────────────────────────────

# Definisi paket rekomendasi per segmen
PAKET_REKOMENDASI = {
    'Pelanggan Baru': [
        {'nama': 'Paket Perkenalan',  'isi': 'Kopi Tubruk + Pisang Goreng Madu',  'harga': 43000, 'product_names': ['Kopi Tubruk', 'Pisang Goreng Madu']},
        {'nama': 'Paket Hemat Pagi',  'isi': 'Kopi Susu Gula Aren + Roti Bakar',  'harga': 42000, 'product_names': ['Kopi Susu Gula Aren', 'Roti Bakar Bandung']},
    ],
    'Pelanggan Biasa': [
        {'nama': 'Paket Reguler',     'isi': 'Aceh Gayo + Roti Bakar Bandung',    'harga': 48000, 'product_names': ['Aceh Gayo', 'Roti Bakar Bandung']},
        {'nama': 'Paket Sore Santai', 'isi': 'Kopi Susu Gula Aren + Pisang Goreng', 'harga': 47000, 'product_names': ['Kopi Susu Gula Aren', 'Pisang Goreng Madu']},
    ],
    'Pelanggan Setia': [
        {'nama': 'Paket Premium',  'isi': 'Papua Wamena + Toraja Kalosi',      'harga': 62000, 'product_names': ['Papua Wamena', 'Toraja Kalosi']},
        {'nama': 'Paket Eksklusif',   'isi': 'Aceh Gayo + Papua Wamena',          'harga': 63000, 'product_names': ['Aceh Gayo', 'Papua Wamena']},
    ],
}

def resolve_paket_products(paket_list):
    """Tambahkan product_ids ke setiap paket berdasarkan product_names dari DB."""
    result = []
    for paket in paket_list:
        products = []
        for name in paket.get('product_names', []):
            p = Product.query.filter(Product.name.ilike(f"%{name}%")).first()
            if p:
                products.append({'id': p.id, 'name': p.name, 'price': p.price})
        result.append({**paket, 'products': products})
    return result

def get_customer_segment(user_id):
    """
    Ambil data order customer dari DB, lalu prediksi segmennya pakai K-Means.
    Return: dict berisi segmen, statistik, dan paket rekomendasi.
    """
    if not kmeans_model or not user_id:
        return None

    try:
        # Ambil semua order customer dari database
        orders = Order.query.filter_by(user_id=user_id).all()

        # Belum pernah order sama sekali
        if not orders:
            return {
                'segmen': 'Pelanggan Baru',
                'jumlah_order': 0,
                'total_belanja': 0,
                'hari_terakhir': '-',
                'paket': resolve_paket_products(PAKET_REKOMENDASI['Pelanggan Baru']),
                'emoji': '🌱',
            }

        # Hitung fitur
        jumlah_order  = len(orders)
        total_belanja = sum(o.total for o in orders)

        last_order = max(orders, key=lambda o: o.created_at)
        hari_sejak = (datetime.utcnow() - last_order.created_at).days

        # Buat DataFrame agar feature names cocok (hindari warning)
        data_baru = pd.DataFrame(
            [[jumlah_order, total_belanja, hari_sejak]],
            columns=['jumlah_order', 'total_belanja', 'hari_sejak_order_terakhir']
        )

        # Prediksi
        data_scaled = scaler.transform(data_baru)
        cluster     = kmeans_model.predict(data_scaled)[0]
        segmen      = label_map[cluster]

        emoji_map = {
            'Pelanggan Baru':   '🌱',
            'Pelanggan Biasa':  '',
            'Pelanggan Setia':  '',
        }

        return {
            'segmen':        segmen,
            'jumlah_order':  jumlah_order,
            'total_belanja': total_belanja,
            'hari_terakhir': hari_sejak,
            'paket':         resolve_paket_products(PAKET_REKOMENDASI.get(segmen, [])),
            'emoji':         emoji_map.get(segmen, ''),
        }

    except Exception as e:
        print(f"Error prediksi segmen: {e}")
        return None

# ── SEED ────────────────────────────────────────────────────────────────────

def migrate_database():
    """Tambah kolom baru ke tabel yang sudah ada jika belum ada (safe migration)."""
    with db.engine.connect() as conn:
        from sqlalchemy import text, inspect
        inspector = inspect(db.engine)
        order_cols = [c['name'] for c in inspector.get_columns('order')]
        if 'user_id' not in order_cols:
            conn.execute(text('ALTER TABLE "order" ADD COLUMN user_id INTEGER REFERENCES user(id)'))
            conn.commit()
            print("✅ Migrasi: kolom user_id berhasil ditambahkan ke tabel order.")

def seed_database():
    if Product.query.count() == 0:
        items = [
            Product(name='Kopi Susu Gula Aren', category='khas', price=22000,
                description='Campuran espresso lokal dengan susu segar dan pemanis gula aren organik.',
                image_front='public/gradientborder1363-pyp8-500h.png',
                image_back='public/gradientborder1364-z4x-500h.png'),
            Product(name='Kopi Tubruk', category='khas', price=18000,
                description='Metode penyajian tradisional Indonesia dengan ampas kopi halus yang nikmat.',
                image_front='public/gradientborder1374-qvc-500h.png',
                image_back='public/gradientborder1375-72h-500h.png'),
            Product(name='Papua Wamena', category='manual', price=35000,
                description='Biji kopi single origin dari dataran tinggi Wamena, fruity dan bright.',
                image_front='public/gradientborder1399-rvko-400h.png',
                image_back='public/gradientborder1400-yank-400h.png'),
            Product(name='Toraja Kalosi', category='manual', price=32000,
                description='Body penuh, rasa dark chocolate, dan aroma rempah khas Toraja.',
                image_front='public/gradientborder1412-fuab-400h.png',
                image_back='public/gradientborder1413-ful-400h.png'),
            Product(name='Aceh Gayo', category='manual', price=28000,
                description='Keasaman rendah, earthy, sangat smooth. Single origin Gayo terbaik.',
                image_front='public/gradientborder1425-iuff-400h.png',
                image_back='public/gradientborder1426-s6xs-400h.png'),
            Product(name='Pisang Goreng Madu', category='camilan', price=25000,
                description='Pisang kepok goreng dengan siraman madu asli dan taburan wijen.',
                image_front='public/gradientborder1434-49i-200h.png',
                image_back='public/gradientborder1435-vt1i-200h.png'),
            Product(name='Roti Bakar Bandung', category='camilan', price=20000,
                description='Roti tebal panggang dengan isian cokelat dan keju melimpah.',
                image_front='public/gradientborder1448-gs4w-200h.png',
                image_back='public/gradientborder1449-l7vi-200h.png'),
        ]
        db.session.add_all(items)
        db.session.commit()

    admin_user = User.query.filter_by(email='admin@arsitekkopi.com').first()
    if not admin_user:
        admin = User(name='Admin Utama', email='admin@arsitekkopi.com',
                     password_hash=generate_password_hash('admin123'), role='admin')
        db.session.add(admin)
        db.session.commit()
    elif admin_user.role != 'admin':
        admin_user.role = 'admin'
        db.session.commit()

# ── CART HELPERS ─────────────────────────────────────────────────────────────

def get_cart():
    return session.get('cart', [])

def save_cart(cart):
    session['cart'] = cart
    session.modified = True

def cart_summary():
    cart  = get_cart()
    count = sum(i['qty'] for i in cart)
    total = sum(i['price'] * i['qty'] for i in cart)
    return count, total

# ── AUTH HELPERS & ROUTES ────────────────────────────────────────────────────

def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            flash('Silakan login terlebih dahulu.', 'error')
            return redirect(url_for('login', next=request.url))
        return f(*args, **kwargs)
    return decorated_function

def admin_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session or session.get('user_role') != 'admin':
            abort(403)
        return f(*args, **kwargs)
    return decorated_function

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email    = request.form.get('email')
        password = request.form.get('password')
        user     = User.query.filter_by(email=email).first()
        if user and check_password_hash(user.password_hash, password):
            session['user_id']   = user.id
            session['user_name'] = user.name
            session['user_role'] = user.role
            next_page = request.args.get('next')
            if user.role == 'admin':
                return redirect(next_page or url_for('admin_dashboard'))
            return redirect(next_page or url_for('index'))
        flash('Email atau password salah.', 'error')
    return render_template('login.html', title='Login')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        name     = request.form.get('name')
        email    = request.form.get('email')
        password = request.form.get('password')
        if User.query.filter_by(email=email).first():
            flash('Email sudah terdaftar.', 'error')
        else:
            new_user = User(name=name, email=email,
                            password_hash=generate_password_hash(password))
            db.session.add(new_user)
            db.session.commit()
            flash('Registrasi berhasil. Silakan login.', 'success')
            return redirect(url_for('login'))
    return render_template('register.html', title='Register')

@app.route('/logout')
def logout():
    session.pop('user_id',   None)
    session.pop('user_name', None)
    session.pop('user_role', None)
    session.pop('cart',      None)
    return redirect(url_for('index'))

# ── HALAMAN ──────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    c, t = cart_summary()
    # ✅ BARU: prediksi segmen customer yang sedang login
    user_id  = session.get('user_id')
    segmen_info = get_customer_segment(user_id) if user_id else None
    return render_template('index.html', title='Beranda',
                           cart_count=c, cart_total=t,
                           segmen_info=segmen_info)

@app.route('/menu')
def menu():
    c, t = cart_summary()
    # ✅ BARU: prediksi segmen untuk tampilkan paket rekomendasi di menu
    user_id     = session.get('user_id')
    segmen_info = get_customer_segment(user_id) if user_id else None
    return render_template('menu.html', title='Menu',
        products_khas    = Product.query.filter_by(category='khas',    is_available=True).all(),
        products_manual  = Product.query.filter_by(category='manual',  is_available=True).all(),
        products_camilan = Product.query.filter_by(category='camilan', is_available=True).all(),
        cart_count=c, cart_total=t,
        segmen_info=segmen_info)

@app.route('/detail/<int:product_id>')
def detail(product_id):
    product = Product.query.get_or_404(product_id)
    c, t    = cart_summary()
    return render_template('detail.html', title=product.name,
                           product=product, cart_count=c, cart_total=t)

@app.route('/checkout', methods=['GET', 'POST'])
@login_required
def checkout():
    cart = get_cart()
    c, t = cart_summary()

    if request.method == 'POST':
        if not cart:
            return redirect(url_for('menu'))
        delivery_type    = request.form.get('delivery', 'pickup')
        delivery_address = request.form.get('address', '')
        payment_method   = request.form.get('payment', 'cash')
        subtotal    = sum(i['price'] * i['qty'] for i in cart)
        service_fee = 5000
        tax         = int(subtotal * 0.11)
        grand_total = subtotal + service_fee + tax
        code = 'CA-' + ''.join(random.choices(string.digits, k=4))
        while Order.query.filter_by(order_code=code).first():
            code = 'CA-' + ''.join(random.choices(string.digits, k=4))
        order = Order(
            # ✅ BARU: simpan user_id saat checkout
            user_id          = session.get('user_id'),
            order_code       = code,
            delivery_type    = delivery_type,
            delivery_address = delivery_address,
            payment_method   = payment_method,
            subtotal         = subtotal,
            service_fee      = service_fee,
            tax              = tax,
            total            = grand_total,
            status           = 'confirmed'
        )
        db.session.add(order)
        db.session.flush()
        for item in cart:
            opts = item.get('size', '') + ' / ' + item.get('temp', '')
            if item.get('addons'):
                opts += ' / ' + ', '.join(item['addons'])
            db.session.add(OrderItem(
                order_id     = order.id,
                product_id   = item.get('product_id'),
                product_name = item['name'],
                price        = item['price'],
                quantity     = item['qty'],
                options      = opts
            ))
        db.session.commit()
        session.pop('cart', None)
        return redirect(url_for('order_confirm', order_code=code))

    subtotal    = sum(i['price'] * i['qty'] for i in cart)
    service_fee = 5000
    tax         = int(subtotal * 0.11)
    grand_total = subtotal + service_fee + tax
    return render_template('checkout.html', title='Pembayaran',
        cart=cart, subtotal=subtotal, service_fee=service_fee,
        tax=tax, grand_total=grand_total, cart_count=c, cart_total=t)

@app.route('/order/<order_code>')
def order_confirm(order_code):
    order = Order.query.filter_by(order_code=order_code).first_or_404()
    return render_template('order_confirm.html',
                           title='Pesanan Dikonfirmasi', order=order)

# ── CART API ─────────────────────────────────────────────────────────────────

@app.route('/cart/add', methods=['POST'])
def cart_add():
    data       = request.get_json()
    # Hanya terima permintaan dari pengguna yang sudah login
    if 'user_id' not in session:
        return jsonify({'error': 'login_required'}), 401
    product_id = data.get('product_id')
    size       = data.get('size', 'kecil')
    temp       = data.get('temp', 'es')
    addons     = data.get('addons', [])
    product    = Product.query.get(product_id)
    if not product:
        return jsonify({'error': 'Produk tidak ditemukan'}), 404
    cart = get_cart()
    key  = f"{product_id}_{size}_{temp}_{'_'.join(sorted(addons))}"
    for item in cart:
        if item.get('key') == key:
            item['qty'] += 1
            save_cart(cart)
            c, t = cart_summary()
            return jsonify({'success': True, 'cart_count': c, 'cart_total': t})
    cart.append({'key': key, 'product_id': product_id, 'name': product.name,
        'price': product.price, 'size': size, 'temp': temp, 'addons': addons,
        'qty': 1, 'image': product.image_back})
    save_cart(cart)
    c, t = cart_summary()
    return jsonify({'success': True, 'cart_count': c, 'cart_total': t})

@app.route('/cart/add_paket', methods=['POST'])
def cart_add_paket():
    """Tambahkan semua produk dalam satu paket ke keranjang berdasarkan nama produk."""
    data          = request.get_json()
    product_names = data.get('product_names', [])
    if not product_names:
        return jsonify({'error': 'Tidak ada produk'}), 400

    # Hanya terima permintaan dari pengguna yang sudah login
    if 'user_id' not in session:
        return jsonify({'error': 'login_required'}), 401

    cart   = get_cart()
    added  = 0
    errors = []

    for name in product_names:
        product = Product.query.filter(Product.name.ilike(f'%{name}%')).first()
        if not product:
            errors.append(name)
            continue
        key = f"{product.id}_kecil_es_"
        found = False
        for item in cart:
            if item.get('key') == key:
                item['qty'] += 1
                found = True
                break
        if not found:
            cart.append({
                'key': key, 'product_id': product.id, 'name': product.name,
                'price': product.price, 'size': 'kecil', 'temp': 'es',
                'addons': [], 'qty': 1, 'image': product.image_back or ''
            })
        added += 1

    save_cart(cart)
    c, t = cart_summary()
    return jsonify({'success': True, 'cart_count': c, 'cart_total': t,
                    'added': added, 'errors': errors})

@app.route('/cart/remove', methods=['POST'])
def cart_remove():
    key  = request.get_json().get('key')
    cart = [i for i in get_cart() if i.get('key') != key]
    save_cart(cart)
    c, t = cart_summary()
    return jsonify({'success': True, 'cart_count': c, 'cart_total': t})

@app.route('/cart/update', methods=['POST'])
def cart_update():
    data = request.get_json()
    key  = data.get('key')
    qty  = int(data.get('qty', 1))
    cart = get_cart()
    for item in cart:
        if item.get('key') == key:
            if qty <= 0:
                cart.remove(item)
            else:
                item['qty'] = qty
            break
    save_cart(cart)
    c, t = cart_summary()
    return jsonify({'success': True, 'cart_count': c, 'cart_total': t})

@app.route('/cart/data')
def cart_data():
    c, t = cart_summary()
    return jsonify({'cart': get_cart(), 'cart_count': c, 'cart_total': t})

# ── ADMIN ─────────────────────────────────────────────────────────────────────

@app.route('/admin')
@admin_required
def admin_dashboard():
    orders        = Order.query.order_by(Order.created_at.desc()).all()
    total_revenue = sum(o.total for o in orders if o.status == 'completed')
    total_orders  = len(orders)
    pending_orders = len([o for o in orders if o.status in ['pending', 'confirmed']])
    return render_template('admin.html', title='Admin Dashboard',
                           orders=orders, total_revenue=total_revenue,
                           total_orders=total_orders, pending_orders=pending_orders)

@app.route('/admin/order/<int:order_id>/status', methods=['POST'])
@admin_required
def update_order_status(order_id):
    order      = Order.query.get_or_404(order_id)
    new_status = request.form.get('status')
    if new_status:
        order.status = new_status
        db.session.commit()
    return redirect(url_for('admin_dashboard'))

@app.route('/admin/products')
@admin_required
def admin_products():
    products = Product.query.all()
    return render_template('admin_products.html', products=products)

@app.route('/admin/products/add', methods=['GET', 'POST'])
@admin_required
def admin_product_add():
    if request.method == 'POST':
        name         = request.form.get('name')
        category     = request.form.get('category')
        price        = request.form.get('price')
        is_available = 'is_available' in request.form
        image_back   = request.form.get('image_back', '')
        new_product  = Product(name=name, category=category, price=price,
                               is_available=is_available, image_back=image_back)
        db.session.add(new_product)
        db.session.commit()
        flash('Produk berhasil ditambahkan!', 'success')
        return redirect(url_for('admin_products'))
    return render_template('admin_product_form.html', product=None)

@app.route('/admin/products/edit/<int:product_id>', methods=['GET', 'POST'])
@admin_required
def admin_product_edit(product_id):
    product = Product.query.get_or_404(product_id)
    if request.method == 'POST':
        product.name         = request.form.get('name')
        product.category     = request.form.get('category')
        product.price        = request.form.get('price')
        product.is_available = 'is_available' in request.form
        product.image_back   = request.form.get('image_back', '')
        db.session.commit()
        flash('Produk berhasil diperbarui!', 'success')
        return redirect(url_for('admin_products'))
    return render_template('admin_product_form.html', product=product)

@app.route('/admin/products/delete/<int:product_id>', methods=['POST'])
@admin_required
def admin_product_delete(product_id):
    product = Product.query.get_or_404(product_id)
    db.session.delete(product)
    db.session.commit()
    flash('Produk berhasil dihapus!', 'success')
    return redirect(url_for('admin_products'))

@app.route('/admin/customers')
@admin_required
def admin_customers():
    customers = User.query.filter_by(role='customer').order_by(User.created_at.desc()).all()
    return render_template('admin_customers.html', customers=customers)

# ── ERROR ─────────────────────────────────────────────────────────────────────

@app.errorhandler(404)
def page_not_found(e):
    return render_template('404.html', title='Halaman Tidak Ditemukan'), 404

# ── MAIN ──────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    with app.app_context():
        db.create_all()
        migrate_database()
        seed_database()
    app.run(debug=True)