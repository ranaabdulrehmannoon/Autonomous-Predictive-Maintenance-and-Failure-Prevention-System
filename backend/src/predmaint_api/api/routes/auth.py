"""Authentication and user administration endpoints."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Query, status
from fastapi.security import OAuth2PasswordRequestForm

from predmaint_api.api.deps import Accounts, Admin, CurrentUser, Engineer, Paging, limit_auth
from predmaint_api.db.enums import UserRole
from predmaint_api.schemas.common import Page
from predmaint_api.schemas.resources import (
    PasswordChange,
    ProfileUpdate,
    TokenOut,
    UserBrief,
    UserCreate,
    UserOut,
    UserRegister,
    UserUpdate,
)

auth_router = APIRouter(prefix="/auth", tags=["Authentication"])
users_router = APIRouter(prefix="/users", tags=["Users"])


@auth_router.post(
    "/register",
    response_model=UserOut,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(limit_auth)],
    summary="Register a new account (viewer role)",
)
def register(data: UserRegister, accounts: Accounts) -> object:
    return accounts.register(data)


@auth_router.post(
    "/login",
    response_model=TokenOut,
    dependencies=[Depends(limit_auth)],
    summary="Exchange email and password for an access token",
)
def login(form: Annotated[OAuth2PasswordRequestForm, Depends()], accounts: Accounts) -> object:
    """OAuth2 password flow: send ``username`` (the email) and ``password`` as form fields."""
    user, token, lifetime = accounts.authenticate(form.username, form.password)
    return TokenOut(access_token=token, expires_in=lifetime, user=UserOut.model_validate(user))


@auth_router.get("/me", response_model=UserOut, summary="The authenticated user")
def me(user: CurrentUser) -> object:
    return user


@auth_router.patch("/me", response_model=UserOut, summary="Update my own profile")
def update_me(data: ProfileUpdate, user: CurrentUser, accounts: Accounts) -> object:
    return accounts.update_profile(user, data)


@auth_router.post(
    "/me/password",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(limit_auth)],
    summary="Change my password (the current password is required)",
)
def change_password(data: PasswordChange, user: CurrentUser, accounts: Accounts) -> None:
    accounts.change_password(user, data)


@users_router.get("", response_model=Page[UserOut], summary="List users (admin)")
def list_users(
    _: Admin,
    accounts: Accounts,
    paging: Paging,
    role: UserRole | None = None,
    is_active: bool | None = None,
    search: Annotated[
        str | None, Query(max_length=100, description="Email or name contains")
    ] = None,
    sort: Annotated[
        str | None, Query(description="email, full_name, created_at, last_login_at")
    ] = None,
) -> object:
    items, total = accounts.search(paging, role=role, is_active=is_active, search=search, sort=sort)
    return Page[UserOut].build(list(items), total, paging)


@users_router.get(
    "/assignable",
    response_model=list[UserBrief],
    summary="Users that tickets can be assigned to",
)
def assignable_users(_: Engineer, accounts: Accounts) -> object:
    return accounts.assignable()


@users_router.post(
    "", response_model=UserOut, status_code=status.HTTP_201_CREATED, summary="Create a user (admin)"
)
def create_user(data: UserCreate, admin: Admin, accounts: Accounts) -> object:
    return accounts.create_user(data, admin)


@users_router.get("/{user_id}", response_model=UserOut, summary="Get a user (admin)")
def get_user(user_id: int, _: Admin, accounts: Accounts) -> object:
    return accounts.get(user_id)


@users_router.patch(
    "/{user_id}", response_model=UserOut, summary="Change a user's name, role or status (admin)"
)
def update_user(user_id: int, data: UserUpdate, admin: Admin, accounts: Accounts) -> object:
    return accounts.update(user_id, data, admin)
