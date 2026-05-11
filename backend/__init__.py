from flask import Flask

from backend.config import Config
from backend.extensions import cache, db, login_manager
from backend.routes.admin import admin_bp
from backend.routes.api import api_bp
from backend.routes.auth import auth_bp
from backend.routes.main import main_bp
from backend.models.user import User


def create_app(config_class=Config):
    app = Flask(
        __name__,
        template_folder="../templates",
        static_folder="../static",
    )
    app.config.from_object(config_class)

    db.init_app(app)
    login_manager.init_app(app)
    cache.init_app(app)
    login_manager.login_view = "auth.login"

    @login_manager.user_loader
    def load_user(user_id):
        return db.session.get(User, int(user_id))

    app.register_blueprint(auth_bp)
    app.register_blueprint(main_bp)
    app.register_blueprint(api_bp, url_prefix="/api")
    app.register_blueprint(admin_bp, url_prefix="/admin")

    with app.app_context():
        db.create_all()
        User.ensure_default_admin()

    return app
